#!/bin/bash
# 启动TensorBoard服务

PORT=${1:-6006}

cd "$(dirname "$0")/.."

echo "============================================================"
echo "启动 TensorBoard"
echo "============================================================"
echo "日志目录: runs/"
echo "端口: $PORT"
echo ""

# 检查虚拟环境
if [ -z "$VIRTUAL_ENV" ]; then
    echo "激活虚拟环境..."
    source venv/bin/activate
fi

# 检查tensorboard是否安装
if ! python -c "import tensorboard" 2>/dev/null; then
    echo "安装 tensorboard..."
    pip install tensorboard
fi

echo "============================================================"
echo "TensorBoard 启动中..."
echo "============================================================"
echo ""
echo "访问方式："
echo ""
echo "1. 本地访问（如果你在本机）："
echo "   http://localhost:$PORT"
echo ""
echo "2. 远程访问（如果你通过SSH连接）："
echo "   在本地机器运行端口转发："
echo "   ssh -L $PORT:localhost:$PORT s202507030@<服务器地址>"
echo "   然后访问: http://localhost:$PORT"
echo ""
echo "3. 服务器访问："
echo "   http://$(hostname):$PORT"
echo ""
echo "按 Ctrl+C 停止 TensorBoard"
echo "============================================================"
echo ""

tensorboard --logdir=runs/ --port=$PORT --bind_all


