import json
import os
import re
from abc import ABC, abstractmethod

import numpy as np
from openai.embeddings_utils import (
    distances_from_embeddings,
    indices_of_nearest_neighbors_from_distances,
)


ATTITUDE_ORDER = {"prefer": 0, "like": 1, "neutral": 2, "dislike": 3, "avoid": 4}


class BaseMemoryBackend(ABC):
    @abstractmethod
    def load_memory(self, owner, path, batch_user=None):
        pass

    @abstractmethod
    def serialize_for_prompt(self, adapter, **kwargs):
        pass

    @abstractmethod
    def retrieve_relevant_memory(self, adapter, **kwargs):
        pass

    @abstractmethod
    def update_memory(self, adapter, new_memory=None, **kwargs):
        pass

    @abstractmethod
    def save_memory(self, owner, path):
        pass


class UserTextMemoryAdapter:
    def __init__(self, agent):
        self.agent = agent


class ItemTextMemoryAdapter:
    def __init__(self, agent):
        self.agent = agent


class StructuredUserMemoryStore:
    def __init__(self, initial_text=""):
        self.short_term_units = []
        self.long_term_units = []
        self.latest_committed_units = []
        self.step_counter = 0
        self.memory_id_counter = 0
        self.last_raw_text = initial_text
        if initial_text:
            units = self._parse_text_to_units(initial_text)
            self.short_term_units = self._clone_units(units)
            self.latest_committed_units = self._clone_units(units)
            self.long_term_units = self._clone_units(units)

    def _next_timestamp(self):
        self.step_counter += 1
        return self.step_counter

    def _next_memory_id(self):
        self.memory_id_counter += 1
        return f"m{self.memory_id_counter}"

    def _tokenize(self, text):
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}

    def _ensure_period(self, text):
        text = text.strip()
        if not text:
            return text
        if text[-1] not in ".!?":
            return text + "."
        return text

    def _extract_attitude(self, clause):
        lowered = clause.lower()
        if "avoid" in lowered:
            return "avoid"
        if "prefer" in lowered:
            return "prefer"
        if "dislike" in lowered or "don't like" in lowered or "do not like" in lowered or "hate" in lowered:
            return "dislike"
        if "like" in lowered or "love" in lowered or "enjoy" in lowered:
            return "like"
        return "neutral"

    def _extract_entity_or_aspect(self, clause, attitude):
        lowered = clause.strip()
        patterns = {
            "avoid": [r"\bavoid\b"],
            "prefer": [r"\bprefer\b"],
            "dislike": [r"\bdislike\b", r"\bdon't like\b", r"\bdo not like\b", r"\bhate\b"],
            "like": [r"\blike\b", r"\blove\b", r"\benjoy\b"],
            "neutral": [],
        }
        cleaned = lowered
        for pattern in patterns.get(attitude, []):
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(i|am|really|very|more|most|the user)\b", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
        return cleaned if cleaned else lowered.strip()

    def _parse_text_to_units(self, text, source_step=None, confidence=1.0):
        normalized = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
        if not normalized:
            return []

        clauses = [clause.strip(" ,") for clause in re.split(r"[.;]", normalized) if clause.strip(" ,")]
        if not clauses:
            clauses = [normalized]

        timestamp = self._next_timestamp()
        units = []
        for clause in clauses:
            attitude = self._extract_attitude(clause)
            units.append(
                {
                    "memory_id": self._next_memory_id(),
                    "entity_or_aspect": self._extract_entity_or_aspect(clause, attitude),
                    "attitude": attitude,
                    "timestamp": timestamp,
                    "confidence": float(confidence),
                    "evidence": self._ensure_period(clause),
                    "source_step": source_step,
                }
            )
        return units

    def _clone_units(self, units):
        return [dict(unit) for unit in units]

    def _merge_unit_into_long_term(self, unit):
        for existing in self.long_term_units:
            if (
                existing["entity_or_aspect"].lower() == unit["entity_or_aspect"].lower()
                and existing["attitude"] == unit["attitude"]
            ):
                existing["timestamp"] = max(existing["timestamp"], unit["timestamp"])
                existing["confidence"] = max(existing["confidence"], unit["confidence"])
                existing["evidence"] = unit["evidence"]
                if unit["source_step"] is not None:
                    existing["source_step"] = unit["source_step"]
                return
        self.long_term_units.append(dict(unit))

    def ingest_short_term_text(self, text, source_step=None, confidence=1.0):
        self.last_raw_text = text
        self.short_term_units = self._parse_text_to_units(text, source_step=source_step, confidence=confidence)
        return self.short_term_units

    def ingest_committed_text(self, text, source_step=None, confidence=1.0):
        units = self._parse_text_to_units(text, source_step=source_step, confidence=confidence)
        self.latest_committed_units = self._clone_units(units)
        self.short_term_units = self._clone_units(units)
        self.long_term_units = self._clone_units(units)
        self.last_raw_text = text
        return units

    def commit_short_term(self):
        if self.short_term_units:
            self.latest_committed_units = self._clone_units(self.short_term_units)
            self.long_term_units = self._clone_units(self.short_term_units)
        return self.latest_committed_units

    def retrieve_long_term(self, query_text="", top_k=4, exclude_units=None):
        if not self.long_term_units:
            return []

        exclude_keys = set()
        exclude_ids = set()
        if exclude_units is not None:
            for unit in exclude_units:
                exclude_keys.add((unit["entity_or_aspect"].lower(), unit["attitude"], unit["evidence"]))
                if "memory_id" in unit:
                    exclude_ids.add(unit["memory_id"])

        query_tokens = self._tokenize(query_text)
        scored_units = []
        for idx, unit in enumerate(self.long_term_units):
            unit_key = (unit["entity_or_aspect"].lower(), unit["attitude"], unit["evidence"])
            if unit_key in exclude_keys or unit.get("memory_id") in exclude_ids:
                continue
            unit_tokens = self._tokenize(unit["entity_or_aspect"] + " " + unit["evidence"])
            overlap = len(query_tokens.intersection(unit_tokens)) if query_tokens else 0
            score = (
                overlap,
                unit["confidence"],
                -ATTITUDE_ORDER.get(unit["attitude"], ATTITUDE_ORDER["neutral"]),
                unit["timestamp"],
                idx,
            )
            scored_units.append((score, unit))

        scored_units.sort(key=lambda item: item[0], reverse=True)
        return [dict(unit) for _, unit in scored_units[:top_k]]

    def serialize_units(self, units, max_units=6):
        if not units:
            return ""

        deduped = []
        seen = set()
        for unit in units:
            evidence = self._ensure_period(unit["evidence"])
            if evidence.lower() in seen:
                continue
            seen.add(evidence.lower())
            deduped.append((unit["timestamp"], unit["confidence"], evidence))

        deduped.sort(key=lambda item: (item[0], item[1]), reverse=True)
        serialized = " ".join(item[2] for item in deduped[:max_units]).strip()
        return re.sub(r"\s+", " ", serialized).strip()

    def build_prompt_view(self, use_short_term=True, top_k=4, max_units=6):
        anchor_units = self.short_term_units if use_short_term else self.latest_committed_units
        anchor_units = self._clone_units(anchor_units)
        anchor_text = self.serialize_units(anchor_units, max_units=max_units)
        retrieved_units = self.retrieve_long_term(anchor_text, top_k=top_k, exclude_units=anchor_units)
        combined_units = anchor_units + retrieved_units
        prompt_text = self.serialize_units(combined_units, max_units=max_units)
        if prompt_text:
            return prompt_text
        if anchor_text:
            return anchor_text
        return self._ensure_period(self.last_raw_text)

    def render_memory_inventory(self, use_short_term=True, max_units=12):
        units = self.short_term_units if use_short_term else self.latest_committed_units
        rendered = []
        for unit in units[:max_units]:
            rendered.append(
                f"{unit['memory_id']} | {unit['attitude']} | confidence={unit['confidence']:.2f} | "
                f"aspect={unit['entity_or_aspect']} | evidence={self._ensure_period(unit['evidence'])}"
            )
        return "\n".join(rendered) if rendered else "[no editable memory units]"

    def get_units(self, use_short_term=True):
        units = self.short_term_units if use_short_term else self.latest_committed_units
        return self._clone_units(units)

    def select_topk_by_context(
        self,
        current_user_context="",
        pos_item_description="",
        neg_item_description="",
        candidate_context="",
        top_k=3,
        use_short_term=True,
    ):
        units = self.get_units(use_short_term=use_short_term)
        if not units:
            return [], []

        top_k = max(1, int(top_k))
        current_tokens = self._tokenize(current_user_context)
        pos_tokens = self._tokenize(pos_item_description)
        neg_tokens = self._tokenize(neg_item_description)
        candidate_tokens = self._tokenize(candidate_context)
        all_query_tokens = current_tokens.union(pos_tokens).union(neg_tokens).union(candidate_tokens)

        scored_units = []
        for idx, unit in enumerate(units):
            unit_tokens = self._tokenize(unit["entity_or_aspect"] + " " + unit["evidence"])
            current_overlap = len(unit_tokens.intersection(current_tokens))
            pos_overlap = len(unit_tokens.intersection(pos_tokens))
            neg_overlap = len(unit_tokens.intersection(neg_tokens))
            candidate_overlap = len(unit_tokens.intersection(candidate_tokens))
            sparse_overlap = len(unit_tokens.intersection(all_query_tokens))
            score = (
                2.0 * pos_overlap
                + 2.0 * neg_overlap
                + 1.5 * candidate_overlap
                + 1.0 * current_overlap
                + 0.5 * sparse_overlap
                + 0.1 * float(unit["confidence"])
                + 0.001 * float(unit["timestamp"])
            )
            scored_units.append(
                (
                    score,
                    idx,
                    unit,
                    {
                        "memory_id": unit["memory_id"],
                        "score": round(float(score), 6),
                        "current_overlap": current_overlap,
                        "pos_overlap": pos_overlap,
                        "neg_overlap": neg_overlap,
                        "candidate_overlap": candidate_overlap,
                        "sparse_overlap": sparse_overlap,
                    },
                )
            )

        scored_units.sort(key=lambda item: (item[0], item[2]["confidence"], item[2]["timestamp"], -item[1]), reverse=True)
        selected = scored_units[: min(top_k, len(scored_units))]
        return [dict(item[2]) for item in selected], [item[3] for item in selected]

    def select_stage2_topk_by_context(
        self,
        stage1_units,
        stage1_score_records=None,
        current_user_context="",
        pos_item_description="",
        neg_item_description="",
        candidate_context="",
        top_k=2,
        scoring_mode="heuristic",
    ):
        if not stage1_units:
            return [], [], "stage1_empty_fallback_to_full_memory"

        fallback_reason = "none"
        scoring_mode = str(scoring_mode or "heuristic").lower()
        if scoring_mode not in {"heuristic", "llm_assisted", "hybrid"}:
            scoring_mode = "heuristic"
            fallback_reason = "unsupported_stage2_mode_fallback_to_heuristic"
        elif scoring_mode != "heuristic":
            fallback_reason = f"{scoring_mode}_fallback_to_heuristic"
            scoring_mode = "heuristic"

        top_k = max(1, min(int(top_k), len(stage1_units)))
        current_tokens = self._tokenize(current_user_context)
        pos_tokens = self._tokenize(pos_item_description)
        neg_tokens = self._tokenize(neg_item_description)
        candidate_tokens = self._tokenize(candidate_context)
        all_query_tokens = current_tokens.union(pos_tokens).union(neg_tokens).union(candidate_tokens)
        stage1_score_map = {}
        for record in stage1_score_records or []:
            memory_id = record.get("memory_id")
            if memory_id is None:
                continue
            stage1_score_map[memory_id] = float(record.get("score", 0.0))

        scored_units = []
        for idx, unit in enumerate(stage1_units):
            unit_tokens = self._tokenize(unit["entity_or_aspect"] + " " + unit["evidence"])
            current_overlap = len(unit_tokens.intersection(current_tokens))
            pos_overlap = len(unit_tokens.intersection(pos_tokens))
            neg_overlap = len(unit_tokens.intersection(neg_tokens))
            candidate_overlap = len(unit_tokens.intersection(candidate_tokens))
            sparse_overlap = len(unit_tokens.intersection(all_query_tokens))
            if unit["attitude"] in {"prefer", "like"}:
                contrast_bonus = pos_overlap - neg_overlap
            elif unit["attitude"] in {"avoid", "dislike"}:
                contrast_bonus = neg_overlap - pos_overlap
            else:
                contrast_bonus = candidate_overlap

            stage1_score = stage1_score_map.get(unit["memory_id"], 0.0)
            score = (
                0.6 * stage1_score
                + 2.5 * contrast_bonus
                + 1.2 * current_overlap
                + 1.0 * candidate_overlap
                + 0.5 * sparse_overlap
                + 0.4 * float(unit["confidence"])
                + 0.002 * float(unit["timestamp"])
            )
            scored_units.append(
                (
                    score,
                    idx,
                    unit,
                    {
                        "memory_id": unit["memory_id"],
                        "score": round(float(score), 6),
                        "stage1_score": round(float(stage1_score), 6),
                        "contrast_bonus": contrast_bonus,
                        "current_overlap": current_overlap,
                        "pos_overlap": pos_overlap,
                        "neg_overlap": neg_overlap,
                        "candidate_overlap": candidate_overlap,
                        "sparse_overlap": sparse_overlap,
                        "confidence": round(float(unit["confidence"]), 6),
                        "timestamp": unit["timestamp"],
                        "attitude": unit["attitude"],
                    },
                )
            )

        scored_units.sort(key=lambda item: (item[0], item[2]["confidence"], item[2]["timestamp"], -item[1]), reverse=True)
        selected = scored_units[:top_k]
        return [dict(item[2]) for item in selected], [item[3] for item in selected], fallback_reason

    def _validate_attitude(self, attitude):
        return attitude in ATTITUDE_ORDER

    def _validate_confidence(self, confidence):
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            return False
        return 0.0 <= confidence <= 1.0

    def _find_unit_index(self, units, memory_id):
        for idx, unit in enumerate(units):
            if unit.get("memory_id") == memory_id:
                return idx
        return None

    def _get_active_units_for_edit(self):
        if self.short_term_units:
            return self._clone_units(self.short_term_units)
        return self._clone_units(self.latest_committed_units)

    def _apply_add(self, units, op, source_step=None):
        entity = str(op.get("entity_or_aspect", "")).strip()
        attitude = str(op.get("attitude", "")).strip()
        evidence = str(op.get("evidence", "")).strip()
        confidence = op.get("confidence")
        if not entity or not evidence or not self._validate_attitude(attitude) or not self._validate_confidence(confidence):
            return None, "invalid ADD arguments"
        unit = {
            "memory_id": self._next_memory_id(),
            "entity_or_aspect": entity,
            "attitude": attitude,
            "timestamp": self._next_timestamp(),
            "confidence": float(confidence),
            "evidence": self._ensure_period(evidence),
            "source_step": op.get("source_step", source_step),
        }
        units.append(unit)
        return unit, None

    def _apply_revise(self, units, op):
        memory_id = op.get("memory_id")
        updated_fields = op.get("updated_fields", {})
        if not memory_id or not isinstance(updated_fields, dict) or not updated_fields:
            return None, "invalid REVISE arguments"
        idx = self._find_unit_index(units, memory_id)
        if idx is None:
            return None, "unknown memory_id"
        allowed_fields = {"entity_or_aspect", "attitude", "confidence", "evidence", "source_step"}
        if any(field not in allowed_fields for field in updated_fields):
            return None, "unsupported revise field"
        revised = dict(units[idx])
        if "attitude" in updated_fields and not self._validate_attitude(updated_fields["attitude"]):
            return None, "invalid attitude"
        if "confidence" in updated_fields and not self._validate_confidence(updated_fields["confidence"]):
            return None, "invalid confidence"
        for field, value in updated_fields.items():
            if field == "evidence":
                revised[field] = self._ensure_period(str(value).strip())
            elif field == "confidence":
                revised[field] = float(value)
            elif field == "entity_or_aspect":
                revised[field] = str(value).strip()
            else:
                revised[field] = value
        if not revised["entity_or_aspect"] or not revised["evidence"]:
            return None, "empty revised content"
        revised["timestamp"] = self._next_timestamp()
        units[idx] = revised
        return revised, None

    def _apply_delete(self, units, op):
        memory_id = op.get("memory_id")
        reason = str(op.get("reason", "")).strip()
        if not memory_id or not reason:
            return None, "invalid DELETE arguments"
        idx = self._find_unit_index(units, memory_id)
        if idx is None:
            return None, "unknown memory_id"
        deleted = units.pop(idx)
        return {"memory_id": memory_id, "deleted_unit": deleted, "reason": reason}, None

    def _apply_decay(self, units, op):
        memory_id = op.get("memory_id")
        factor = op.get("factor")
        try:
            factor = float(factor)
        except (TypeError, ValueError):
            return None, "invalid factor"
        if not memory_id or not (0.0 <= factor <= 1.0):
            return None, "invalid DECAY arguments"
        idx = self._find_unit_index(units, memory_id)
        if idx is None:
            return None, "unknown memory_id"
        units[idx] = dict(units[idx])
        units[idx]["confidence"] = max(0.0, min(1.0, units[idx]["confidence"] * factor))
        units[idx]["timestamp"] = self._next_timestamp()
        return units[idx], None

    def _apply_merge(self, units, op):
        memory_id_1 = op.get("memory_id_1")
        memory_id_2 = op.get("memory_id_2")
        if not memory_id_1 or not memory_id_2 or memory_id_1 == memory_id_2:
            return None, "invalid MERGE arguments"
        idx_1 = self._find_unit_index(units, memory_id_1)
        idx_2 = self._find_unit_index(units, memory_id_2)
        if idx_1 is None or idx_2 is None:
            return None, "unknown memory_id"
        unit_1 = dict(units[idx_1])
        unit_2 = dict(units[idx_2])
        overlap = self._tokenize(unit_1["entity_or_aspect"]).intersection(self._tokenize(unit_2["entity_or_aspect"]))
        if unit_1["attitude"] != unit_2["attitude"] or not overlap:
            return None, "MERGE is too ambiguous"
        unit_1["confidence"] = max(unit_1["confidence"], unit_2["confidence"])
        unit_1["timestamp"] = self._next_timestamp()
        unit_1["evidence"] = self._ensure_period(f"{unit_1['evidence']} {unit_2['evidence']}".strip())
        units[idx_1] = unit_1
        del units[idx_2]
        return {"merged_into": unit_1["memory_id"], "removed": unit_2["memory_id"]}, None

    def apply_operations(self, operations, source_step=None):
        working_units = self._get_active_units_for_edit()
        accepted_ops = []
        rejected_ops = []
        dispatch = {
            "ADD": self._apply_add,
            "REVISE": self._apply_revise,
            "DELETE": self._apply_delete,
            "DECAY": self._apply_decay,
            "MERGE": self._apply_merge,
        }

        for op in operations:
            op_name = str(op.get("op", "")).upper()
            if op_name not in dispatch:
                rejected_ops.append({"operation": op, "reason": "unsupported op"})
                continue
            if op_name == "ADD":
                result, error = dispatch[op_name](working_units, op, source_step=source_step)
            else:
                result, error = dispatch[op_name](working_units, op)
            if error is not None:
                rejected_ops.append({"operation": op, "reason": error})
                continue
            accepted_record = dict(op)
            accepted_record["op"] = op_name
            accepted_record["result"] = result
            accepted_ops.append(accepted_record)

        if accepted_ops:
            self.short_term_units = self._clone_units(working_units)
        return accepted_ops, rejected_ops

    def to_dict(self):
        return {
            "short_term_units": self._clone_units(self.short_term_units),
            "long_term_units": self._clone_units(self.long_term_units),
            "latest_committed_units": self._clone_units(self.latest_committed_units),
            "step_counter": self.step_counter,
            "memory_id_counter": self.memory_id_counter,
            "last_raw_text": self.last_raw_text,
        }

    @classmethod
    def from_dict(cls, payload):
        store = cls()
        store.short_term_units = store._clone_units(payload.get("short_term_units", []))
        store.long_term_units = store._clone_units(payload.get("long_term_units", []))
        store.latest_committed_units = store._clone_units(payload.get("latest_committed_units", []))
        store.step_counter = int(payload.get("step_counter", 0))
        store.memory_id_counter = int(payload.get("memory_id_counter", 0))
        store.last_raw_text = payload.get("last_raw_text", "")
        return store


class StructuredUserMemoryAdapter(UserTextMemoryAdapter):
    def __init__(self, agent):
        super().__init__(agent)
        initial_text = agent.memory_1[-1] if len(agent.memory_1) else ""
        self.store = StructuredUserMemoryStore(initial_text)
        self.last_raw_update_payload = None
        self.last_proposed_ops = []
        self.last_accepted_ops = []
        self.last_rejected_ops = []
        self.last_retrieved_memory_ids = []
        self.last_retrieval_scores = []
        self.last_stage1_recalled_ids = []
        self.last_stage1_scores = []
        self.last_stage2_selected_ids = []
        self.last_stage2_scores = []
        self.last_injected_memory_count = 0
        self.last_retrieval_fallback = "initial_full_view"
        self.last_prompt_length = 0
        self.last_prompt_phase = ""
        prompt_text = self.store.build_prompt_view(use_short_term=True)
        if len(agent.memory_1):
            agent.memory_1[-1] = prompt_text
        if len(agent.update_memory):
            agent.update_memory[-1] = prompt_text
        agent.structured_memory_inventory = self.store.render_memory_inventory(use_short_term=True)


class TextMemoryBackend(BaseMemoryBackend):
    def make_user_adapter(self, agent):
        return UserTextMemoryAdapter(agent)

    def make_item_adapter(self, agent):
        return ItemTextMemoryAdapter(agent)

    def _structured_user_path(self, path, user_token):
        return os.path.join(path, f"user_structured_memory_{user_token}.json")

    def _load_user_file(self, owner, path):
        loaded_users = {}
        with open(f"{path}/user", "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                user, user_description = line.strip().split("\t")
                loaded_users[owner.user_token_id[user]] = user_description
        return loaded_users

    def _load_user_side_channels(self, owner, batch_user, path):
        if batch_user is None:
            return
        for user in batch_user:
            user_id = int(user)
            owner.user_agents[user_id].historical_interactions = np.load(
                f"{path}/user_embeddings_{owner.user_id_token[user_id]}.npy",
                allow_pickle=True,
            ).item()
            owner.rec_agent.user_examples[user_id] = np.load(
                f"{path}/user_examples_{owner.user_id_token[user_id]}.npy",
                allow_pickle=True,
            ).item()

    def _load_item_memory(self, owner, path):
        for item in range(owner.n_items):
            item_token = owner.item_id_token[int(item)]
            item_path = f"{path}/item_embeddings_{item_token}.npy"
            if os.path.exists(item_path):
                self.update_memory(
                    owner.item_memory[int(item)],
                    np.load(item_path, allow_pickle=True).item(),
                    load=True,
                )

    def load_memory(self, owner, path, batch_user=None):
        loaded_users = self._load_user_file(owner, path)
        for user_id, user_description in loaded_users.items():
            self.update_memory(owner.user_memory[user_id], user_description, load=True)

        self._load_user_side_channels(owner, batch_user, path)
        self._load_item_memory(owner, path)

    def serialize_for_prompt(self, adapter, use_update_memory=True, **kwargs):
        if isinstance(adapter, UserTextMemoryAdapter):
            if use_update_memory:
                return adapter.agent.update_memory[-1]
            return adapter.agent.memory_1[-1]
        if isinstance(adapter, ItemTextMemoryAdapter):
            return adapter.agent.update_memory[-1]
        raise TypeError(f"Unsupported adapter type: {type(adapter)}")

    def retrieve_relevant_memory(self, adapter, query_embedding=None, generate_embedding=None):
        if isinstance(adapter, ItemTextMemoryAdapter):
            if query_embedding is None:
                return list(adapter.agent.memory_embedding.keys())[-1]
            item_embeddings = list(adapter.agent.memory_embedding.values())
            distances = distances_from_embeddings(query_embedding, item_embeddings)
            indices = indices_of_nearest_neighbors_from_distances(distances)[0]
            return list(adapter.agent.memory_embedding.keys())[indices]

        if isinstance(adapter, UserTextMemoryAdapter):
            user_his_descriptions = adapter.agent.memory_1[1:-1]
            user_his_description_embeddings = generate_embedding(user_his_descriptions)
            distances = distances_from_embeddings(query_embedding, user_his_description_embeddings)
            index = indices_of_nearest_neighbors_from_distances(distances)[0]
            return user_his_descriptions[index]

        raise TypeError(f"Unsupported adapter type: {type(adapter)}")

    def update_memory(self, adapter, new_memory=None, commit=False, load=False, embedding=None, update_mode=None, source_step=None):
        if isinstance(adapter, UserTextMemoryAdapter):
            if load:
                adapter.agent.memory_1.append(new_memory)
            elif commit:
                adapter.agent.memory_1.append(adapter.agent.update_memory[-1])
            else:
                adapter.agent.update_memory.append(new_memory)
            return

        if isinstance(adapter, ItemTextMemoryAdapter):
            if load:
                adapter.agent.memory_embedding = new_memory
            elif commit:
                adapter.agent.memory_embedding[new_memory] = embedding
            else:
                adapter.agent.update_memory.append(new_memory)
            return

        raise TypeError(f"Unsupported adapter type: {type(adapter)}")

    def _save_item_memory(self, owner, path):
        for item_id, item_context in owner.item_agents.items():
            np.save(
                f"{path}/item_embeddings_{owner.item_id_token[item_id]}.npy",
                item_context.memory_embedding,
            )

    def _save_user_memory(self, owner, path):
        with open(f"{path}/user", "w", encoding="utf-8") as f:
            f.write("user_id:token\tuser_description:token_seq\n")
            for user_id, user_context in owner.user_agents.items():
                user_description = self.serialize_for_prompt(
                    owner.user_memory[user_id], use_update_memory=False
                )
                f.write(str(owner.user_id_token[user_id]) + "\t" + user_description.replace("\n", " ") + "\n")
                np.save(
                    f"{path}/user_embeddings_{owner.user_id_token[user_id]}.npy",
                    user_context.historical_interactions,
                )
                np.save(
                    f"{path}/user_examples_{owner.user_id_token[user_id]}.npy",
                    owner.rec_agent.user_examples[int(user_id)],
                )

    def save_memory(self, owner, path):
        if not os.path.exists(path):
            os.makedirs(path)
        self._save_item_memory(owner, path)
        self._save_user_memory(owner, path)

    def run_compatibility_checks(self, owner):
        sample_user_id = next(iter(owner.user_agents))
        sample_item_id = next(
            item_id for item_id, adapter in owner.item_memory.items() if len(adapter.agent.memory_embedding)
        )

        user_agent = owner.user_agents[sample_user_id]
        item_agent = owner.item_agents[sample_item_id]

        assert self.serialize_for_prompt(owner.user_memory[sample_user_id]) == user_agent.update_memory[-1]
        assert (
            self.serialize_for_prompt(owner.user_memory[sample_user_id], use_update_memory=False)
            == user_agent.memory_1[-1]
        )
        assert self.serialize_for_prompt(owner.item_memory[sample_item_id]) == item_agent.update_memory[-1]
        assert (
            self.retrieve_relevant_memory(owner.item_memory[sample_item_id])
            == list(item_agent.memory_embedding.keys())[-1]
        )


class StructuredUserMemoryBackend(TextMemoryBackend):
    def make_user_adapter(self, agent):
        return StructuredUserMemoryAdapter(agent)

    def _sync_user_agent_views(self, adapter, append_update=False, append_memory=False, use_short_term=True):
        prompt_text = adapter.store.build_prompt_view(use_short_term=use_short_term)
        inventory_text = adapter.store.render_memory_inventory(use_short_term=use_short_term)
        adapter.agent.structured_memory_inventory = inventory_text
        if append_update:
            adapter.agent.update_memory.append(prompt_text)
        elif len(adapter.agent.update_memory):
            adapter.agent.update_memory[-1] = prompt_text
        else:
            adapter.agent.update_memory.append(prompt_text)

        if append_memory:
            adapter.agent.memory_1.append(prompt_text)
        elif len(adapter.agent.memory_1):
            adapter.agent.memory_1[-1] = prompt_text
        else:
            adapter.agent.memory_1.append(prompt_text)
        return prompt_text

    def _reset_retrieval_log(self, adapter, use_short_term=True, fallback_reason="full_memory_path"):
        units = adapter.store.get_units(use_short_term=use_short_term)
        adapter.last_stage1_recalled_ids = [unit["memory_id"] for unit in units]
        adapter.last_stage1_scores = []
        adapter.last_stage2_selected_ids = [unit["memory_id"] for unit in units]
        adapter.last_stage2_scores = []
        adapter.last_retrieved_memory_ids = [unit["memory_id"] for unit in units]
        adapter.last_retrieval_scores = []
        adapter.last_injected_memory_count = len(units)
        adapter.last_retrieval_fallback = fallback_reason

    def _serialize_with_stage1_retrieval(self, adapter, use_short_term=True, **kwargs):
        if "enable_structured_retrieval" not in kwargs:
            return adapter.store.build_prompt_view(use_short_term=use_short_term)

        enable_structured_retrieval = kwargs.get("enable_structured_retrieval", False)
        retrieval_topk = kwargs.get("retrieval_topk", 3)
        enable_stage2_selection = kwargs.get("enable_stage2_selection", False)
        stage2_topk = kwargs.get("stage2_topk", 2)
        stage2_scoring_mode = kwargs.get("stage2_scoring_mode", "heuristic")
        current_user_context = kwargs.get("current_user_context", "")
        pos_item_description = kwargs.get("pos_item_description", "")
        neg_item_description = kwargs.get("neg_item_description", "")
        candidate_context = kwargs.get("candidate_context", "")

        if not enable_structured_retrieval:
            self._reset_retrieval_log(
                adapter, use_short_term=use_short_term, fallback_reason="stage1_disabled_full_memory"
            )
            return adapter.store.build_prompt_view(use_short_term=use_short_term)

        stage1_units, stage1_score_records = adapter.store.select_topk_by_context(
            current_user_context=current_user_context,
            pos_item_description=pos_item_description,
            neg_item_description=neg_item_description,
            candidate_context=candidate_context,
            top_k=retrieval_topk,
            use_short_term=use_short_term,
        )
        adapter.last_stage1_recalled_ids = [unit["memory_id"] for unit in stage1_units]
        adapter.last_stage1_scores = stage1_score_records
        fallback_reason = "none"

        if not stage1_units:
            self._reset_retrieval_log(
                adapter, use_short_term=use_short_term, fallback_reason="stage1_empty_full_memory"
            )
            return adapter.store.build_prompt_view(use_short_term=use_short_term)

        final_units = [dict(unit) for unit in stage1_units]
        final_score_records = list(stage1_score_records)
        if enable_stage2_selection:
            final_units, final_score_records, fallback_reason = adapter.store.select_stage2_topk_by_context(
                stage1_units=stage1_units,
                stage1_score_records=stage1_score_records,
                current_user_context=current_user_context,
                pos_item_description=pos_item_description,
                neg_item_description=neg_item_description,
                candidate_context=candidate_context,
                top_k=stage2_topk,
                scoring_mode=stage2_scoring_mode,
            )
            if not final_units:
                final_units = [dict(unit) for unit in stage1_units]
                final_score_records = list(stage1_score_records)
                if fallback_reason == "none":
                    fallback_reason = "stage2_empty_fallback_to_stage1"
        else:
            fallback_reason = "stage2_disabled"

        adapter.last_stage2_selected_ids = [unit["memory_id"] for unit in final_units]
        adapter.last_stage2_scores = final_score_records
        adapter.last_retrieved_memory_ids = list(adapter.last_stage2_selected_ids)
        adapter.last_retrieval_scores = list(final_score_records)
        adapter.last_injected_memory_count = len(final_units)
        adapter.last_retrieval_fallback = fallback_reason

        final_topk = stage2_topk if enable_stage2_selection else retrieval_topk
        serialized = adapter.store.serialize_units(final_units, max_units=max(1, int(final_topk)))
        if serialized:
            return serialized

        self._reset_retrieval_log(
            adapter, use_short_term=use_short_term, fallback_reason="empty_serialization_full_memory"
        )
        return adapter.store.build_prompt_view(use_short_term=use_short_term)

    def serialize_for_prompt(self, adapter, use_update_memory=True, **kwargs):
        if isinstance(adapter, StructuredUserMemoryAdapter):
            return self._serialize_with_stage1_retrieval(
                adapter, use_short_term=use_update_memory, **kwargs
            )
        return super().serialize_for_prompt(adapter, use_update_memory=use_update_memory, **kwargs)

    def retrieve_relevant_memory(self, adapter, query_embedding=None, generate_embedding=None):
        if isinstance(adapter, StructuredUserMemoryAdapter):
            if adapter.store.long_term_units:
                return adapter.store.build_prompt_view(use_short_term=False)
            return adapter.agent.memory_1[-1]
        return super().retrieve_relevant_memory(
            adapter, query_embedding=query_embedding, generate_embedding=generate_embedding
        )

    def update_memory(self, adapter, new_memory=None, commit=False, load=False, embedding=None, update_mode=None, source_step=None):
        if not isinstance(adapter, StructuredUserMemoryAdapter):
            return super().update_memory(
                adapter, new_memory=new_memory, commit=commit, load=load, embedding=embedding, update_mode=update_mode, source_step=source_step
            )

        if isinstance(new_memory, dict) and source_step is None:
            source_step = new_memory.get("source_step")

        if load:
            if isinstance(new_memory, dict):
                adapter.store = StructuredUserMemoryStore.from_dict(new_memory)
                self._sync_user_agent_views(adapter, append_update=False, append_memory=True, use_short_term=False)
            else:
                adapter.store.ingest_committed_text(new_memory)
                self._sync_user_agent_views(adapter, append_update=False, append_memory=True, use_short_term=False)
            return

        if commit:
            adapter.store.commit_short_term()
            self._sync_user_agent_views(adapter, append_update=False, append_memory=True, use_short_term=False)
            return

        adapter.last_raw_update_payload = new_memory
        adapter.last_proposed_ops = []
        adapter.last_accepted_ops = []
        adapter.last_rejected_ops = []

        if update_mode == "structured_user_ops":
            operations = []
            parse_error = None
            if isinstance(new_memory, dict):
                operations = new_memory.get("operations", [])
                parse_error = new_memory.get("parse_error")
            if not isinstance(operations, list):
                operations = []
            adapter.last_proposed_ops = operations
            if parse_error:
                adapter.last_rejected_ops = [{"operation": adapter.last_raw_update_payload, "reason": parse_error}]
                self._sync_user_agent_views(adapter, append_update=True, append_memory=False, use_short_term=True)
                return
            accepted_ops, rejected_ops = adapter.store.apply_operations(operations, source_step=source_step)
            adapter.last_accepted_ops = accepted_ops
            adapter.last_rejected_ops = rejected_ops
            self._sync_user_agent_views(adapter, append_update=True, append_memory=False, use_short_term=True)
            return

        adapter.store.ingest_short_term_text(new_memory)
        self._sync_user_agent_views(adapter, append_update=True, append_memory=False, use_short_term=True)

    def load_memory(self, owner, path, batch_user=None):
        loaded_users = self._load_user_file(owner, path)
        for user_id, user_description in loaded_users.items():
            structured_path = self._structured_user_path(path, owner.user_id_token[user_id])
            if os.path.exists(structured_path):
                with open(structured_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                adapter = owner.user_memory[user_id]
                adapter.store = StructuredUserMemoryStore.from_dict(payload)
                self._sync_user_agent_views(adapter, append_update=False, append_memory=True, use_short_term=False)
            else:
                self.update_memory(owner.user_memory[user_id], user_description, load=True)

        self._load_user_side_channels(owner, batch_user, path)
        self._load_item_memory(owner, path)

    def save_memory(self, owner, path):
        super().save_memory(owner, path)
        for user_id, adapter in owner.user_memory.items():
            if not isinstance(adapter, StructuredUserMemoryAdapter):
                continue
            structured_path = self._structured_user_path(path, owner.user_id_token[user_id])
            with open(structured_path, "w", encoding="utf-8") as f:
                json.dump(adapter.store.to_dict(), f, ensure_ascii=True, indent=2)

    def run_compatibility_checks(self, owner):
        super().run_compatibility_checks(owner)
        sample_user_id = next(iter(owner.user_memory))
        adapter = owner.user_memory[sample_user_id]
        if not isinstance(adapter, StructuredUserMemoryAdapter):
            return
        assert len(adapter.store.long_term_units) >= 1
        assert self.serialize_for_prompt(adapter) == adapter.agent.update_memory[-1]
        assert self.serialize_for_prompt(adapter, use_update_memory=False) == adapter.agent.memory_1[-1]


def build_memory_backend(memory_backend):
    if memory_backend == "text":
        return TextMemoryBackend()
    if memory_backend == "structured_user":
        return StructuredUserMemoryBackend()
    raise NotImplementedError(f"Unsupported memory backend: {memory_backend}")
