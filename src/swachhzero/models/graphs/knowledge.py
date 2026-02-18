"""Knowledge graph embedding models for environmental ontologies.

Provides TransE, RotatE, and a unified :class:`KnowledgeGraphEmbedder`
for learning distributed representations of entities and relations in
environmental knowledge graphs.  Supports link prediction, relation
prediction, and negative-sampling training.

Scoring conventions follow the *lower-is-better* distance paradigm
(negative distances are used as scores so that *higher score = more
plausible*).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from swachhzero.core.logging import get_logger

__all__ = [
    "TransE",
    "RotatE",
    "KnowledgeGraphEmbedder",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Initialisation helpers
# ---------------------------------------------------------------------------


def _uniform_init(emb: nn.Embedding, bound: float) -> None:
    """In-place uniform initialisation for an embedding table."""
    nn.init.uniform_(emb.weight, -bound, bound)


# ═══════════════════════════════════════════════════════════════════════════
# TransE
# ═══════════════════════════════════════════════════════════════════════════


class TransE(nn.Module):
    """TransE knowledge-graph embedding model.

    Models each relation *r* as a translation in embedding space::

        h + r ≈ t   ⟹   score = −‖h + r − t‖_p

    Args:
        num_entities: Total number of entities.
        num_relations: Total number of relation types.
        embed_dim: Embedding dimensionality.
        p_norm: Norm order for distance (1 or 2).
        margin: Margin for the ranking loss.

    Shapes:
        - head / tail: ``(B,)`` entity indices
        - relation:    ``(B,)`` relation indices
        - score:       ``(B,)`` plausibility scores (higher = better)
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embed_dim: int = 256,
        p_norm: int = 2,
        margin: float = 6.0,
    ) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embed_dim = embed_dim
        self.p_norm = p_norm
        self.margin = margin

        self.entity_emb = nn.Embedding(num_entities, embed_dim)
        self.relation_emb = nn.Embedding(num_relations, embed_dim)

        bound = 6.0 / math.sqrt(embed_dim)
        _uniform_init(self.entity_emb, bound)
        _uniform_init(self.relation_emb, bound)
        # Normalise relation embeddings to unit ball
        with torch.no_grad():
            self.relation_emb.weight.div_(
                self.relation_emb.weight.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            )

        logger.info(
            "transe_initialized",
            num_entities=num_entities,
            num_relations=num_relations,
            embed_dim=embed_dim,
        )

    def _score(
        self,
        h: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Raw score: −‖h + r − t‖_p.

        Args:
            h: Head embeddings ``(B, D)``.
            r: Relation embeddings ``(B, D)``.
            t: Tail embeddings ``(B, D)``.

        Returns:
            Scores ``(B,)``.
        """
        return -torch.norm(h + r - t, p=self.p_norm, dim=-1)

    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """Score a batch of (head, relation, tail) triples.

        Args:
            head: ``(B,)`` entity indices.
            relation: ``(B,)`` relation indices.
            tail: ``(B,)`` entity indices.

        Returns:
            Scores ``(B,)`` — higher is more plausible.
        """
        h = self.entity_emb(head)
        r = self.relation_emb(relation)
        t = self.entity_emb(tail)
        return self._score(h, r, t)

    def margin_loss(
        self,
        pos_head: torch.Tensor,
        pos_rel: torch.Tensor,
        pos_tail: torch.Tensor,
        neg_head: torch.Tensor,
        neg_tail: torch.Tensor,
    ) -> torch.Tensor:
        """Margin-based ranking loss.

        Args:
            pos_head, pos_rel, pos_tail: Positive triple indices ``(B,)``.
            neg_head, neg_tail: Corrupted (negative) entity indices ``(B,)``.

        Returns:
            Scalar loss.
        """
        pos_score = self.forward(pos_head, pos_rel, pos_tail)
        neg_score = self.forward(neg_head, pos_rel, neg_tail)
        # margin loss:  max(0, margin - pos_score + neg_score)
        return F.relu(self.margin + neg_score - pos_score).mean()


# ═══════════════════════════════════════════════════════════════════════════
# RotatE
# ═══════════════════════════════════════════════════════════════════════════


class RotatE(nn.Module):
    """RotatE knowledge-graph embedding model.

    Models each relation as a rotation in complex space::

        t ≈ h ∘ r   where  |r_i| = 1

    This formulation can model symmetry, antisymmetry, inversion,
    and composition patterns.

    Args:
        num_entities: Total number of entities.
        num_relations: Total number of relation types.
        embed_dim: Embedding dimensionality (**real** dim; complex dim is
            ``embed_dim // 2``).
        margin: Margin for the ranking loss.
        epsilon: Small constant for numerical stability.

    Shapes:
        - head / tail: ``(B,)`` entity indices
        - relation:    ``(B,)`` relation indices
        - score:       ``(B,)`` plausibility scores
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embed_dim: int = 256,
        margin: float = 6.0,
        epsilon: float = 2.0,
    ) -> None:
        super().__init__()
        assert embed_dim % 2 == 0, "embed_dim must be even for RotatE"
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embed_dim = embed_dim
        self.half_dim = embed_dim // 2
        self.margin = margin
        self.epsilon = epsilon

        self.entity_emb = nn.Embedding(num_entities, embed_dim)
        # Relation embeddings are *phase angles* in [−π, π]
        self.relation_phase = nn.Embedding(num_relations, self.half_dim)

        bound = (margin + epsilon) / embed_dim
        _uniform_init(self.entity_emb, bound)
        nn.init.uniform_(self.relation_phase.weight, -math.pi, math.pi)

        logger.info(
            "rotate_initialized",
            num_entities=num_entities,
            num_relations=num_relations,
            embed_dim=embed_dim,
        )

    def _to_complex(self, x: torch.Tensor) -> torch.Tensor:
        """Split real embedding ``(B, D)`` into complex ``(B, D//2)``."""
        re, im = x[..., : self.half_dim], x[..., self.half_dim :]
        return torch.complex(re, im)

    def _score(
        self,
        h: torch.Tensor,
        phase: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute RotatE score: −‖h ∘ r − t‖.

        Args:
            h: Complex head embeddings ``(B, D//2)``.
            phase: Relation phase angles ``(B, D//2)``.
            t: Complex tail embeddings ``(B, D//2)``.

        Returns:
            Scores ``(B,)``.
        """
        r = torch.complex(torch.cos(phase), torch.sin(phase))
        diff = h * r - t
        return -diff.abs().sum(dim=-1)

    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """Score a batch of triples.

        Args:
            head: ``(B,)`` entity indices.
            relation: ``(B,)`` relation indices.
            tail: ``(B,)`` entity indices.

        Returns:
            Scores ``(B,)``.
        """
        h = self._to_complex(self.entity_emb(head))
        t = self._to_complex(self.entity_emb(tail))
        phase = self.relation_phase(relation)
        return self._score(h, phase, t)

    def margin_loss(
        self,
        pos_head: torch.Tensor,
        pos_rel: torch.Tensor,
        pos_tail: torch.Tensor,
        neg_head: torch.Tensor,
        neg_tail: torch.Tensor,
    ) -> torch.Tensor:
        """Margin-based ranking loss (same interface as :class:`TransE`)."""
        pos_score = self.forward(pos_head, pos_rel, pos_tail)
        neg_score = self.forward(neg_head, pos_rel, neg_tail)
        return F.relu(self.margin + neg_score - pos_score).mean()


# ═══════════════════════════════════════════════════════════════════════════
# Unified KG Embedder
# ═══════════════════════════════════════════════════════════════════════════


class KnowledgeGraphEmbedder(nn.Module):
    """High-level knowledge-graph embedding manager.

    Wraps :class:`TransE` or :class:`RotatE`, adds negative-sampling
    training utilities and prediction helpers (tail prediction, relation
    prediction).

    Args:
        num_entities: Total entity count.
        num_relations: Total relation count.
        embed_dim: Embedding dimensionality.
        method: ``'transe'`` or ``'rotate'``.
        margin: Margin for ranking loss.
        neg_samples: Number of negative samples per positive triple.

    Example::

        embedder = KnowledgeGraphEmbedder(1000, 50, method='rotate')
        loss = embedder.training_step(heads, rels, tails)
        top_k = embedder.predict_tail(h, r, k=10)
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embed_dim: int = 256,
        method: Literal["transe", "rotate"] = "rotate",
        margin: float = 6.0,
        neg_samples: int = 64,
    ) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embed_dim = embed_dim
        self.method = method
        self.neg_samples = neg_samples

        if method == "transe":
            self.model: TransE | RotatE = TransE(
                num_entities, num_relations, embed_dim, margin=margin,
            )
        elif method == "rotate":
            self.model = RotatE(
                num_entities, num_relations, embed_dim, margin=margin,
            )
        else:
            raise ValueError(f"Unknown KG method '{method}'; choose 'transe' or 'rotate'.")

        logger.info(
            "kg_embedder_initialized",
            method=method,
            num_entities=num_entities,
            num_relations=num_relations,
            neg_samples=neg_samples,
        )

    # ---- scoring ---------------------------------------------------------

    def encode_triple(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """Score a batch of triples.

        Args:
            head: ``(B,)`` entity indices.
            relation: ``(B,)`` relation indices.
            tail: ``(B,)`` entity indices.

        Returns:
            Plausibility scores ``(B,)`` (higher = more plausible).
        """
        return self.model(head, relation, tail)

    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """Alias for :meth:`encode_triple`."""
        return self.encode_triple(head, relation, tail)

    # ---- negative sampling -----------------------------------------------

    def _corrupt_triples(
        self,
        head: torch.Tensor,
        tail: torch.Tensor,
        n: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate corrupted triples by replacing head or tail at random.

        Args:
            head: Positive head indices ``(B,)``.
            tail: Positive tail indices ``(B,)``.
            n: Number of negative samples per positive.

        Returns:
            ``(neg_head, neg_tail)`` each of shape ``(B * n,)``.
        """
        B = head.shape[0]
        device = head.device

        # Randomly choose whether to corrupt head or tail per sample
        mask = torch.rand(B * n, device=device) < 0.5

        head_rep = head.repeat_interleave(n)
        tail_rep = tail.repeat_interleave(n)

        random_entities = torch.randint(0, self.num_entities, (B * n,), device=device)

        neg_head = torch.where(mask, random_entities, head_rep)
        neg_tail = torch.where(~mask, random_entities, tail_rep)
        return neg_head, neg_tail

    # ---- training step ---------------------------------------------------

    def training_step(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """Compute margin-ranking loss with negative sampling.

        Args:
            head: Positive head indices ``(B,)``.
            relation: Positive relation indices ``(B,)``.
            tail: Positive tail indices ``(B,)``.

        Returns:
            Scalar loss.
        """
        B = head.shape[0]
        neg_head, neg_tail = self._corrupt_triples(head, tail, self.neg_samples)

        # Expand positive relation to match negatives
        rel_rep = relation.repeat_interleave(self.neg_samples)

        return self.model.margin_loss(
            pos_head=head.repeat_interleave(self.neg_samples),
            pos_rel=rel_rep,
            pos_tail=tail.repeat_interleave(self.neg_samples),
            neg_head=neg_head,
            neg_tail=neg_tail,
        )

    # ---- prediction helpers ----------------------------------------------

    @torch.no_grad()
    def predict_tail(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        k: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the top-*k* most probable tail entities.

        Args:
            head: Scalar or ``(1,)`` head entity index.
            relation: Scalar or ``(1,)`` relation index.
            k: Number of predictions.

        Returns:
            ``(entity_indices, scores)`` — each of shape ``(k,)``.
        """
        head = head.view(1) if head.dim() == 0 else head[:1]
        relation = relation.view(1) if relation.dim() == 0 else relation[:1]

        all_tails = torch.arange(self.num_entities, device=head.device)
        head_rep = head.expand(self.num_entities)
        rel_rep = relation.expand(self.num_entities)

        scores = self.model(head_rep, rel_rep, all_tails)
        top_scores, top_idx = scores.topk(k)
        return top_idx, top_scores

    @torch.no_grad()
    def predict_relation(
        self,
        head: torch.Tensor,
        tail: torch.Tensor,
        k: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the top-*k* most probable relations.

        Args:
            head: Scalar or ``(1,)`` head entity index.
            tail: Scalar or ``(1,)`` tail entity index.
            k: Number of predictions.

        Returns:
            ``(relation_indices, scores)`` — each of shape ``(k,)``.
        """
        head = head.view(1) if head.dim() == 0 else head[:1]
        tail = tail.view(1) if tail.dim() == 0 else tail[:1]

        all_rels = torch.arange(self.num_relations, device=head.device)
        head_rep = head.expand(self.num_relations)
        tail_rep = tail.expand(self.num_relations)

        scores = self.model(head_rep, all_rels, tail_rep)
        top_scores, top_idx = scores.topk(k)
        return top_idx, top_scores

    @torch.no_grad()
    def predict_head(
        self,
        relation: torch.Tensor,
        tail: torch.Tensor,
        k: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the top-*k* most probable head entities.

        Args:
            relation: Scalar or ``(1,)`` relation index.
            tail: Scalar or ``(1,)`` tail entity index.
            k: Number of predictions.

        Returns:
            ``(entity_indices, scores)`` — each of shape ``(k,)``.
        """
        relation = relation.view(1) if relation.dim() == 0 else relation[:1]
        tail = tail.view(1) if tail.dim() == 0 else tail[:1]

        all_heads = torch.arange(self.num_entities, device=tail.device)
        rel_rep = relation.expand(self.num_entities)
        tail_rep = tail.expand(self.num_entities)

        scores = self.model(all_heads, rel_rep, tail_rep)
        top_scores, top_idx = scores.topk(k)
        return top_idx, top_scores

    # ---- embedding access ------------------------------------------------

    def get_entity_embedding(self, entity_ids: torch.Tensor) -> torch.Tensor:
        """Retrieve entity embeddings.

        Args:
            entity_ids: ``(B,)`` entity indices.

        Returns:
            Embedding vectors ``(B, embed_dim)``.
        """
        if isinstance(self.model, TransE):
            return self.model.entity_emb(entity_ids)
        # RotatE
        return self.model.entity_emb(entity_ids)

    def get_relation_embedding(self, relation_ids: torch.Tensor) -> torch.Tensor:
        """Retrieve relation embeddings / phase angles.

        Args:
            relation_ids: ``(B,)`` relation indices.

        Returns:
            Embedding vectors ``(B, embed_dim)`` or phase ``(B, D//2)``.
        """
        if isinstance(self.model, TransE):
            return self.model.relation_emb(relation_ids)
        return self.model.relation_phase(relation_ids)
