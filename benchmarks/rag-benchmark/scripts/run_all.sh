#!/bin/bash
# ===================================================
# RAG Benchmark: 全流程一键执行
# ===================================================
# 用法:
#   ./scripts/run_all.sh              # 全流程执行
#   ./scripts/run_all.sh --skip-collect # 跳过官方文档采集（使用锁定数据）
#   ./scripts/run_all.sh --model-only # 只跑检索评测和生成评测
#
# 注意: 需要先安装依赖:
#   pip install -r requirements.txt
# ===================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/.venv/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

echo "=================================================="
echo " AGI-saber RAG Benchmark — 全流程"
echo "=================================================="
echo ""

SKIP_COLLECT=false
MODEL_ONLY=false

for arg in "$@"; do
    case $arg in
        --skip-collect) SKIP_COLLECT=true ;;
        --model-only) MODEL_ONLY=true ;;
    esac
done

# Step 1: 采集锁定的官方数据
if [ "$SKIP_COLLECT" = false ] && [ "$MODEL_ONLY" = false ]; then
    echo ""
    echo "========== Step 1/7: 采集官方技术文档 =========="
    "$PYTHON" "$SCRIPT_DIR/01_collect_official.py"
    echo ""
fi

# Step 2: 分块
if [ "$MODEL_ONLY" = false ]; then
    echo ""
    echo "========== Step 2/7: 文档分块 =========="
    "$PYTHON" "$SCRIPT_DIR/02_chunk.py"
    echo ""
fi

# Step 3: 构建索引
if [ "$MODEL_ONLY" = false ]; then
    echo ""
    echo "========== Step 3/7: 构建索引 =========="
    "$PYTHON" "$SCRIPT_DIR/03_index.py"
    echo ""
fi

# Step 4: 生成 Golden Queries
if [ "$MODEL_ONLY" = false ]; then
    echo ""
    echo "========== Step 4/7: 生成 Golden Query 候选 =========="
    if [ ! -f "$PROJECT_DIR/data/golden_queries/queries.jsonl" ]; then
        "$PYTHON" "$SCRIPT_DIR/04_gen_queries.py"
        echo ""
        echo "Golden Query 候选已生成，但尚未经过人工抽检。"
        echo "请执行:"
        echo "  $PYTHON $SCRIPT_DIR/04_review_queries.py --export"
        echo "  填写 data/golden_queries/review.csv"
        echo "  $PYTHON $SCRIPT_DIR/04_review_queries.py --import"
        echo "完成后使用 --model-only 继续正式评测。"
        exit 2
    fi
fi

# Step 5: 检索评测
echo ""
echo "========== Step 5/7: 检索评测 =========="
"$PYTHON" "$SCRIPT_DIR/05_retrieval_eval.py"
echo ""

# Step 6: 生成评测 (RAGAS)
echo ""
echo "========== Step 6/7: 生成评测 (RAGAS) =========="
"$PYTHON" "$SCRIPT_DIR/06_generation_eval.py"
echo ""

echo "========== Step 7/7: 发布校验 =========="
"$PYTHON" "$SCRIPT_DIR/07_release.py"
echo ""

echo "=================================================="
echo " ✅ Benchmark 全流程执行完成！"
echo "=================================================="
echo "结果文件:"
echo "  results/retrieval_metrics.json     — 检索评测结果"
echo "  results/generation_metrics.json    — 生成评测结果 (RAGAS)"
echo "  results/generation_raw.json        — RAG 生成原始输出"
echo "=================================================="
