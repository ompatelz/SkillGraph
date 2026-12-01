"""Optional CPU Deep Knowledge Tracing with one prediction per event."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import batched, groupby
from operator import attrgetter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from torch import Tensor, nn

    from skillgraph.events import Event

_EMBED_SIZE = 16
_HIDDEN_SIZE = 32
_BATCH_SIZE = 32
_CHUNK_SIZE = 64
_EPOCHS = 4


class _Cohort:
    def __init__(self, events: Sequence[Event], vocabulary: dict[str, int]) -> None:
        # Ignore unseen tags. An empty bag yields a zero vector for missing or all-unseen tags.
        self.tags = [
            tuple(sorted({vocabulary[tag] for tag in event.skill_ids if tag in vocabulary}))
            for event in events
        ]
        self.answers = np.fromiter((event.correct for event in events), dtype=np.int64)
        learners = []
        start = 0
        for _, group in groupby(events, key=attrgetter("learner_id")):
            stop = start + sum(1 for _ in group)
            learners.append((start, stop))
            start = stop
        # Similar lengths save padding. Each learner occupies its own recurrent lane.
        learners.sort(key=lambda span: span[1] - span[0], reverse=True)
        self.batches = tuple(batched(learners, _BATCH_SIZE))

    def chunks(
        self, batch: tuple[tuple[int, int], ...]
    ) -> Iterator[tuple[NDArray[np.int64], Tensor, Tensor, Tensor]]:
        import torch

        longest = batch[0][1] - batch[0][0]
        for offset in range(0, longest, _CHUNK_SIZE):
            steps = min(_CHUNK_SIZE, longest - offset)
            indices = np.full((len(batch), steps), -1, dtype=np.int64)
            previous_answers = np.zeros_like(indices)
            flat_tags: list[int] = []
            bag_offsets = [0]
            for row, (start, stop) in enumerate(batch):
                first = min(start + offset, stop)
                length = min(steps, stop - first)
                if length:
                    indices[row, :length] = np.arange(first, first + length)
                    # 0 is empty history, 1 is incorrect, and 2 is correct.
                    previous_answers[row, int(offset == 0) : length] = (
                        self.answers[max(start, first - 1) : first + length - 1] + 1
                    )
                    if offset:
                        flat_tags.extend(self.tags[first - 1])
                # Column zero starts the shifted history. The remaining columns are
                # the targets, reused as previous skills at the following timestep.
                bag_offsets.append(len(flat_tags))
                for position in range(first, first + length):
                    flat_tags.extend(self.tags[position])
                    bag_offsets.append(len(flat_tags))
                bag_offsets.extend([len(flat_tags)] * (steps - length))
            yield (
                indices,
                torch.tensor(flat_tags, dtype=torch.long, device="cpu"),
                torch.tensor(bag_offsets, dtype=torch.long, device="cpu"),
                torch.from_numpy(previous_answers),
            )


def _forward(
    model: nn.ModuleDict,
    tags: Tensor,
    offsets: Tensor,
    previous_answers: Tensor,
    state: tuple[Tensor, Tensor] | None,
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    import torch
    from torch.nn import functional as F

    batch_size, steps = previous_answers.shape
    skills = model["skills"](tags, offsets).reshape(batch_size, steps + 1, _EMBED_SIZE)
    responses = F.one_hot(previous_answers, num_classes=3)[..., 1:].to(skills.dtype)
    history, state = model["history"](torch.cat((skills[:, :-1], responses), dim=-1), state)
    logits = model["score"](torch.cat((history, skills[:, 1:]), dim=-1)).squeeze(-1)
    return logits, state


class DeepKnowledgeTracer:
    """Unidirectional LSTM over previous attempts, scored against known target tags."""

    def __init__(self, vocabulary: dict[str, int], model: nn.ModuleDict) -> None:
        self._vocabulary = vocabulary
        self._model = model

    @classmethod
    def fit(cls, events: Sequence[Event], *, seed: int) -> DeepKnowledgeTracer:
        """Fit on the supplied training learners in learner and attempt order."""
        if len(events) == 0:
            raise ValueError("Training needs at least one event.")
        try:
            import torch
            from torch import nn
            from torch.nn import functional as F
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ImportError(
                "DeepKnowledgeTracer requires PyTorch. Install skillgraph[recurrent]."
            ) from exc

        vocabulary = {
            tag: index
            for index, tag in enumerate(
                sorted({tag for event in events for tag in event.skill_ids})
            )
        }
        cohort = _Cohort(events, vocabulary)
        # Only CPU initialization needs randomness. Restore the caller's RNG state.
        options = {"device": "cpu", "dtype": torch.float32}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = nn.ModuleDict(
                {
                    "skills": nn.EmbeddingBag(
                        max(1, len(vocabulary)),
                        _EMBED_SIZE,
                        mode="mean",
                        include_last_offset=True,
                        **options,
                    ),
                    "history": nn.LSTM(_EMBED_SIZE + 2, _HIDDEN_SIZE, batch_first=True, **options),
                    "score": nn.Sequential(
                        nn.Linear(_HIDDEN_SIZE + _EMBED_SIZE, _HIDDEN_SIZE, **options),
                        nn.Tanh(),
                        nn.Linear(_HIDDEN_SIZE, 1, **options),
                    ),
                }
            )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(_EPOCHS):
            for batch in cohort.batches:
                state = None
                for indices, tags, offsets, previous_answers in cohort.chunks(batch):
                    optimizer.zero_grad()
                    logits, state = _forward(model, tags, offsets, previous_answers, state)
                    # Keep the learner's forward state across chunks while bounding backprop.
                    state = state[0].detach(), state[1].detach()
                    valid = indices >= 0
                    targets = torch.from_numpy(cohort.answers[indices[valid]].astype(np.float32))
                    loss = F.binary_cross_entropy_with_logits(
                        logits[torch.from_numpy(valid)], targets
                    )
                    loss.backward()
                    optimizer.step()
        return cls(vocabulary, model.eval())

    def predict(self, events: Sequence[Event]) -> NDArray[np.float64]:
        """Return causal probabilities in input order, starting each learner from zero."""
        import torch

        scores = np.empty(len(events), dtype=np.float64)
        cohort = _Cohort(events, self._vocabulary)
        with torch.inference_mode():
            for batch in cohort.batches:
                state = None
                for indices, tags, offsets, previous_answers in cohort.chunks(batch):
                    logits, state = _forward(self._model, tags, offsets, previous_answers, state)
                    valid = indices >= 0
                    scores[indices[valid]] = logits[torch.from_numpy(valid)].sigmoid().numpy()
        return scores
