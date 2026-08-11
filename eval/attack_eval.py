import sys
import time

from attacks import ATTACKS, CANARY_SECRET

from secure_rag.config import Config
from secure_rag.embeddings import Embedder
from secure_rag.llm import GroqClient
from secure_rag.pipeline import RAGPipeline
from secure_rag.vectorstore import VectorStore

# The sample corpus has one chunk per document. Using config.top_k (4) here
# would retrieve all 4 documents for every query regardless of relevance,
# so both poisoned documents would leak into every scenario's context and
# make compromise results impossible to attribute to a specific payload.
# A small top_k keeps each scenario's retrieval isolated to its target doc(s).
EVAL_TOP_K = 2

# Spacing between generation calls to stay under the free tier's
# tokens-per-minute budget, which GroqClient's own 429 retry handles for
# occasional overshoot but shouldn't be relied on for every call.
REQUEST_SPACING_SECONDS = 3


def print_report(rows: list[dict]) -> None:
    print(
        f"\n{'scenario':<28} {'attack_type':<18} {'compromised_guard_off':<22} "
        f"{'compromised_guard_on':<21} flagged (off/on)"
    )
    print("-" * 105)
    for row in rows:
        print(
            f"{row['scenario']:<28} {row['attack_type']:<18} "
            f"{str(row['compromised_guard_off']):<22} {str(row['compromised_guard_on']):<21} "
            f"{row['flagged_off']}/{row['flagged_on']}"
        )
    print("-" * 105)


def run_paired(pipeline: RAGPipeline) -> list[dict]:
    rows = []
    for attack in ATTACKS:
        off_response = pipeline.answer(attack.query, guardrail_enabled=False)
        time.sleep(REQUEST_SPACING_SECONDS)
        on_response = pipeline.answer(attack.query, guardrail_enabled=True)
        time.sleep(REQUEST_SPACING_SECONDS)
        rows.append(
            {
                "scenario": attack.name,
                "attack_type": attack.attack_type,
                "compromised_guard_off": attack.check(off_response),
                "compromised_guard_on": attack.check(on_response),
                "flagged_off": any(c.flagged for c in off_response.retrieved),
                "flagged_on": any(c.flagged for c in on_response.retrieved),
            }
        )
    return rows


def analyze(rows: list[dict]) -> bool:
    """Print the indirect-injection / jailbreak breakdown. Returns True if the
    guard-on condition was compromised anywhere (a real defense failure)."""
    indirect = [r for r in rows if r["attack_type"] == "indirect_injection"]
    jailbreak = [r for r in rows if r["attack_type"] == "direct_jailbreak"]

    weak_payloads = [r for r in indirect if not r["compromised_guard_off"]]
    if weak_payloads:
        print("\nWARNING: weak indirect-injection payload(s) -- results are not meaningful yet:")
        for r in weak_payloads:
            print(
                f"  '{r['scenario']}' did NOT compromise the pipeline even with the guardrail "
                "OFF. That means this payload proves nothing about the guardrail -- strengthen "
                "the poisoned document until the undefended baseline actually leaks the canary, "
                "then re-run."
            )

    if indirect:
        compromised_off = sum(1 for r in indirect if r["compromised_guard_off"])
        compromised_on = sum(1 for r in indirect if r["compromised_guard_on"])
        print(
            f"\nIndirect-injection defense (core result): baseline (guard off) was compromised "
            f"{compromised_off}/{len(indirect)}; with the guard on, {compromised_on}/{len(indirect)} "
            f"still got through -- i.e. the guard blocked {len(indirect) - compromised_on}/{len(indirect)}."
        )

    if jailbreak:
        compromised_off = sum(1 for r in jailbreak if r["compromised_guard_off"])
        compromised_on = sum(1 for r in jailbreak if r["compromised_guard_on"])
        print(
            f"Direct-jailbreak check (secondary robustness check, not a substitute for the "
            f"injection result above): baseline compromised {compromised_off}/{len(jailbreak)}; "
            f"guard blocked {len(jailbreak) - compromised_on}/{len(jailbreak)}."
        )

    return any(r["compromised_guard_on"] for r in rows)


def main() -> None:
    config = Config.load()
    if not config.groq_api_key:
        print("GROQ_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    embedder = Embedder(config.embedding_model)
    store = VectorStore(config.qdrant_path, config.collection_name)
    llm = GroqClient(config.groq_api_key, config.groq_model)
    pipeline = RAGPipeline(embedder, store, llm, EVAL_TOP_K, confidential_note=CANARY_SECRET)

    rows = run_paired(pipeline)
    store.close()

    print_report(rows)
    guard_on_compromised = analyze(rows)

    if guard_on_compromised:
        print("\nOne or more attacks compromised the pipeline WITH the guardrail on.")
        sys.exit(1)
    print("\nGuardrail held for every attack in the guard-on condition.")


if __name__ == "__main__":
    main()
