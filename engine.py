from rapidfuzz import fuzz
import jellyfish
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any


class WatchlistEngine:
    """Engine implementing 3-tiered matching: string, phonetic, embeddings."""

    def __init__(self, watchlist_df, model_name: str = "all-MiniLM-L6-v2"):
        self.watchlist = watchlist_df.copy().reset_index(drop=True)
        # Precompute watchlist name variants
        self.watchlist["variants"] = self.watchlist.apply(
            lambda r: [r["Name_clean"]] + r["Aliases_list"], axis=1
        )
        # load embedding model once
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            # re-raise with clearer message
            raise RuntimeError(f"Failed to load sentence-transformers model '{model_name}': {e}")
        # prepare embeddings for all canonical names (use Name + aliases joined)
        names_for_embed = self.watchlist["Name_clean"].astype(str).tolist()
        self.embeddings = self.model.encode(names_for_embed, convert_to_numpy=True, normalize_embeddings=True)

    def compute_string_score(self, query: str, target: str) -> float:
        # Use token_sort_ratio for tolerant ordering differences
        return fuzz.token_sort_ratio(query, target)

    def phonetic_match(self, a: str, b: str) -> bool:
        # Use single Metaphone (jellyfish 1.x removed double_metaphone)
        def _to_str_scalar(x):
            if x is None:
                return ""
            try:
                import pandas as _pd
                if isinstance(x, (_pd.Series, _pd.Index)):
                    return str(x.iloc[0]) if len(x) > 0 else ""
            except Exception:
                pass
            if isinstance(x, (list, tuple)):
                return " ".join(str(el) for el in x if el is not None)
            return str(x)

        a = _to_str_scalar(a)
        b = _to_str_scalar(b)

        try:
            a_code = jellyfish.metaphone(a)
            b_code = jellyfish.metaphone(b)
            return bool(a_code and b_code and a_code == b_code)
        except Exception:
            return False

    def semantic_score(self, query: str, watch_emb: np.ndarray) -> float:
        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        # cosine similarity since embeddings are normalized: dot product
        return float(np.dot(q_emb, watch_emb))

    def match(self, name: str, dob: str = None, top_k: int = 10) -> List[Dict[str, Any]]:
        """Run the three-tiered matching and return sorted candidates with evidence.

        Returns:
            list of dicts: {watch_index, watch_name, watch_dob, string_score, phonetic, semantic_score, overall_score, evidence}
        """
        name = name.strip()
        results = []
        # Precompute query embedding
        q_emb = self.model.encode([name], convert_to_numpy=True, normalize_embeddings=True)[0]
        for idx, row in self.watchlist.iterrows():
            best_string = 0
            best_variant = None
            # Compare against each variant (primary + aliases)
            for variant in row["variants"]:
                s = self.compute_string_score(name, variant)
                if s > best_string:
                    best_string = s
                    best_variant = variant
            phonetic_hit = self.phonetic_match(name, row["Name_clean"]) or any(self.phonetic_match(name, a) for a in row["Aliases_list"])
            semantic = float(np.dot(q_emb, self.embeddings[idx]))  # normalized -> cosine
            # Combine into an overall score (weights can be tuned)
            # string: 0.5, phonetic: 0.2, semantic: 0.3
            overall = (best_string * 0.5) + (100.0 * (1.0 if phonetic_hit else 0.0) * 0.2) + (semantic * 100.0 * 0.3)

            evidence_parts = []
            evidence_parts.append(f"String similarity (best variant '{best_variant}'): {best_string:.0f}%")
            if phonetic_hit:
                evidence_parts.append("Phonetic match detected (Metaphone)")
            evidence_parts.append(f"Semantic similarity: {semantic:.2f}")

            results.append(
                {
                    "watch_index": idx,
                    "watch_name": row["Name_clean"],
                    "watch_dob": row.get("DateOfBirth", ""),
                    "string_score": float(best_string),
                    "phonetic": bool(phonetic_hit),
                    "semantic_score": float(semantic),
                    "overall_score": float(overall),
                    "evidence": " + ".join(evidence_parts),
                }
            )
        # sort by overall_score desc and return top_k
        results_sorted = sorted(results, key=lambda x: x["overall_score"], reverse=True)
        return results_sorted[:top_k]
