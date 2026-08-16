"""检索评测：跑基准问答集，输出召回、园区判定、拒答、出图四项指标。

默认只评检索层，不调生成模型，快且便宜：
    python evaluate.py

加 --agent 会额外跑一遍完整问答，校验 Function Calling 的工具路由：
    python evaluate.py --agent

加 --verbose 打印每条的实际命中来源，用来排查失败项：
    python evaluate.py --verbose

加 --multiturn 跑多轮追问用例，校验园区延续和跨园区串答：
    python evaluate.py --multiturn
"""
import argparse
import json
from pathlib import Path

from chunker import PARK_GENERIC, PARK_SEP
from tools import resolve_park, retrieve_hits

DATASET = Path(__file__).resolve().parent / "eval_set.json"


def load_cases() -> list[dict]:
    """读基准集。"""
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    return data["cases"]


def load_multiturn_cases() -> list[dict]:
    """读多轮基准集。"""
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    return data.get("multiturn_cases") or []


def _park_conflict(parks: str, expect_park: str) -> bool:
    """判断一个块的园区标注是否与期望园区冲突。通用块对任何园区都不算冲突。"""
    if not expect_park or parks == PARK_GENERIC:
        return False
    return expect_park not in parks.split(PARK_SEP)


def eval_case(case: dict) -> dict:
    """跑单条用例的检索层，返回各指标的判定结果。None 表示该指标不适用。"""
    question = case["question"]
    # 混合意图的问题，模型只会拿其中一段去检索，整句喂进来测的就不是生产时的真实输入
    query = case.get("search_query") or question
    expect_park = case.get("expect_park")
    expect_sources = case.get("expect_sources") or []
    expect_image = case.get("expect_image")
    expect_refuse = case.get("expect_refuse", False)

    park = resolve_park(query)
    texts, images = retrieve_hits(query)
    hit_names = [hit["name"] for hit in texts]

    result = {
        "id": case["id"],
        "question": question,
        "query": query,
        "note": case.get("note", ""),
        "park_actual": park,
        "hit_names": hit_names,
        "image_names": [img["name"] for img in images],
        "top_score": texts[0]["score"] if texts else None,
    }

    # 园区判定：只在用例指定了期望园区时校验
    result["park_ok"] = (park == expect_park) if expect_park else None

    # 拒答：不该答的题必须文本和图片都为空
    if expect_refuse:
        result["refuse_ok"] = not texts and not images
        result["recall_ok"] = None
        result["conflict_ok"] = None
    else:
        result["refuse_ok"] = None
        # 召回：命中任一可接受来源即算对
        result["recall_ok"] = (
            any(name in expect_sources for name in hit_names) if expect_sources else None
        )
        # 园区冲突：返回的块里不该出现纯属其他园区的内容
        result["conflict_ok"] = (
            not any(_park_conflict(hit["parks"], expect_park) for hit in texts)
            if expect_park
            else None
        )

    # 出图：期望值为 null 时不校验
    result["image_ok"] = (bool(images) == expect_image) if expect_image is not None else None
    return result


def eval_tools(case: dict) -> dict:
    """跑完整问答，校验本次调用的工具是否符合预期。需要调生成模型。"""
    from agent_ask import ask

    expect_tools = case.get("expect_tools") or []
    result = ask(case["question"])
    called = result["tools_called"]
    return {
        "tools_actual": called,
        "tools_ok": sorted(set(called)) == sorted(set(expect_tools)),
        "answer": result["answer"],
    }


def eval_multiturn_case(case: dict) -> list[dict]:
    """按顺序跑完一段多轮会话，逐轮校验园区延续、工具路由、出图和跨园区串答。

    多轮只能端到端跑：园区延续和防串答都做在 agent_ask 里，单看检索层测不出来。
    """
    from agent_ask import ask

    history = []
    park = None
    turn_results = []
    for i, turn in enumerate(case["turns"], start=1):
        question = turn["question"]
        result = ask(question, history=history, park=park)
        park = result["park"]
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]},
        ]

        expect_park = turn.get("expect_park")
        expect_tools = turn.get("expect_tools")
        expect_image = turn.get("expect_image")
        # 回答里冒出别的园区名，基本就是从往轮上下文里抄了数字
        forbid = turn.get("forbid_in_answer") or []
        leaked = [word for word in forbid if word in result["answer"]]

        turn_results.append({
            "id": f"{case['id']}#{i}",
            "note": case.get("note", ""),
            "question": question,
            "answer": result["answer"],
            "park_actual": park,
            "park_ok": (park == expect_park) if expect_park else None,
            "tools_actual": result["tools_called"],
            "tools_ok": (
                sorted(set(result["tools_called"])) == sorted(set(expect_tools))
                if expect_tools is not None
                else None
            ),
            "image_ok": (bool(result["images"]) == expect_image) if expect_image is not None else None,
            "leak_ok": (not leaked) if forbid else None,
            "leaked": leaked,
        })
    return turn_results


def _rate(results: list[dict], key: str) -> tuple[int, int]:
    """统计某个指标的 通过数 / 适用数。"""
    applicable = [r for r in results if r.get(key) is not None]
    passed = [r for r in applicable if r[key]]
    return len(passed), len(applicable)


def _mark(value) -> str:
    """把三态判定渲染成一列宽度固定的文本。"""
    if value is None:
        return "  - "
    return " 通过 " if value else " 失败 "


def _print_summary(results: list[dict], metrics: list[tuple[str, str]]) -> None:
    """打印各指标通过率，并列出有失败项的用例。"""
    print("\n汇总：")
    for label, key in metrics:
        passed, total = _rate(results, key)
        if total:
            print(f"  {label:<16} {passed}/{total}  ({100 * passed / total:.0f}%)")

    failed = [r for r in results if any(r.get(k) is False for _, k in metrics)]
    if failed:
        print(f"\n有失败项的用例 {len(failed)} 条：")
        for r in failed:
            reasons = [label for label, key in metrics if r.get(key) is False]
            print(f"  {r['id']:<22} {'、'.join(reasons)}")
            if r.get("note"):
                print(f"    备注: {r['note']}")


def run_multiturn(verbose: bool) -> None:
    """跑多轮追问用例并打印结果。"""
    cases = load_multiturn_cases()
    if not cases:
        return

    turns = sum(len(case["turns"]) for case in cases)
    print(f"\n\n多轮基准集共 {len(cases)} 段会话、{turns} 轮\n")
    print(f"{'用例':<22}{'园区':<6}{'路由':<6}{'出图':<6}{'串答':<6}{'问题'}")
    print("-" * 76)

    results = []
    for case in cases:
        for turn in eval_multiturn_case(case):
            results.append(turn)
            print(
                f"{turn['id']:<22}"
                f"{_mark(turn['park_ok']):<6}"
                f"{_mark(turn['tools_ok']):<6}"
                f"{_mark(turn['image_ok']):<6}"
                f"{_mark(turn['leak_ok']):<6}"
                f"{turn['question']}"
            )
            if verbose:
                print(f"    生效园区: {turn['park_actual']} | 调用工具: {turn['tools_actual']}")
                if turn["leaked"]:
                    print(f"    回答里出现了不该出现的园区: {turn['leaked']}")
                print(f"    回答: {turn['answer'][:120]}")

    print("-" * 76)
    _print_summary(results, [
        ("园区延续正确率", "park_ok"),
        ("工具路由正确率", "tools_ok"),
        ("出图正确率", "image_ok"),
        ("未串园区率", "leak_ok"),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="园区客服检索评测")
    parser.add_argument("--agent", action="store_true", help="额外校验工具路由，会调生成模型")
    parser.add_argument("--verbose", action="store_true", help="打印每条的实际命中来源")
    parser.add_argument("--multiturn", action="store_true", help="额外跑多轮追问用例，会调生成模型")
    args = parser.parse_args()

    cases = load_cases()
    results = []
    print(f"基准集共 {len(cases)} 条\n")
    print(f"{'用例':<22}{'园区':<6}{'召回':<6}{'冲突':<6}{'出图':<6}{'拒答':<6}{'路由':<6}")
    print("-" * 76)

    for case in cases:
        result = eval_case(case)
        if args.agent:
            result.update(eval_tools(case))
        results.append(result)
        print(
            f"{result['id']:<22}"
            f"{_mark(result['park_ok']):<6}"
            f"{_mark(result['recall_ok']):<6}"
            f"{_mark(result['conflict_ok']):<6}"
            f"{_mark(result['image_ok']):<6}"
            f"{_mark(result['refuse_ok']):<6}"
            f"{_mark(result.get('tools_ok')):<6}"
        )
        if args.verbose:
            print(f"    判定园区: {result['park_actual']}")
            print(f"    命中文本: {result['hit_names']}")
            if result["image_names"]:
                print(f"    命中图片: {result['image_names']}")
            if result["top_score"] is not None:
                print(f"    最高分: {result['top_score']:.3f}")
            if args.agent:
                print(f"    调用工具: {result['tools_actual']}")

    print("-" * 76)
    metrics = [
        ("园区判定正确率", "park_ok"),
        ("召回命中率", "recall_ok"),
        ("园区无冲突率", "conflict_ok"),
        ("出图正确率", "image_ok"),
        ("拒答正确率", "refuse_ok"),
    ]
    if args.agent:
        metrics.append(("工具路由正确率", "tools_ok"))
    _print_summary(results, metrics)

    if args.multiturn:
        run_multiturn(args.verbose)


if __name__ == "__main__":
    main()
