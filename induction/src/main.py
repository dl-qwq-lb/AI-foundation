import os
import json
import click

from src.rules.loader import load_rules
from src.wm.facts import FactSet
from src.engine.inference_engine import InferenceEngine
from src.viz.graphviz_draw import draw_trace_matplotlib

@click.command()
@click.option('--rules', '-r', 'rules_path', required=True, help='规则文件路径 (JSON)')
@click.option('--facts', '-f', 'facts_path', required=True, help='事实文件路径 (JSON)')
def main(rules_path, facts_path):

    print(f"[DEBUG] 工作目录: {os.getcwd()}")
    print(f"[DEBUG] rules_path -> {rules_path}")
    print(f"[DEBUG] facts_path -> {facts_path}")

    rules = load_rules(rules_path)
    print(f"已加载 {len(rules)} 条规则。")

    with open(facts_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        initial_fact_list = data.get("facts", [])

    print(f"初始事实：{initial_fact_list}")

    # 初始化事实库（来源为用户 user）
    facts = FactSet(initial_fact_list, source="user")

    engine = InferenceEngine(rules)
    trace, final_facts = engine.forward_chain(facts)

    print("\n--- 推理过程 ---")
    for step in trace:
        rule_id = step["rule"]
        conds = step["conditions"]
        concl = step["conclusion"]
        print(f"步骤 {step['step']}: 触发规则 {rule_id}: IF {conds} → THEN {concl}")

    print("\n--- 最终事实库 ---")
    print(final_facts.to_list())
    output_dir = "reports/outputs/"
    os.makedirs(output_dir, exist_ok=True)

    png_out = os.path.join(output_dir, "inference_trace.png")

    print("\n[INFO] 正在使用 matplotlib 生成推理流程图 PNG ...")

    png_out = "reports/outputs/inference_trace_mpl.png"
    result_png = draw_trace_matplotlib(trace, initial_fact_list, out_path=png_out)

    print(f"[INFO] 推理流程图已生成：{result_png}")
    print("\n[INFO] 运行结束。")


if __name__ == "__main__":
    main()
