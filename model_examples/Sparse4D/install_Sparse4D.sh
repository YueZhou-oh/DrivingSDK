#!/bin/bash
set -e

# ---------- 设备检测 ----------
device_name=$(python -c "import torch_npu; print(torch_npu.npu.get_device_name(0))" 2>/dev/null)
if echo "$device_name" | grep -q "950"; then
    IS_A5=1
else
    IS_A5=0
fi

src_path=$(pwd)

# ---------- 操作系统判断 ----------
SYSTEM=openeular
grep -q "openEuler" /etc/os-release && SYSTEM=openeular || SYSTEM=ubuntu
echo "系统类别: $SYSTEM"

cd $src_path

## 安装依赖
echo "模型依赖开始安装"
if [ "$IS_A5" -eq 1 ]; then
    pip install -r requirements_pytorch2.7.1_a5.txt
else
    torch_version=$(python -c 'import torch; print(torch.__version__.split("+")[0])')
    case "$torch_version" in
        2.1.*) pip install -r requirements.txt ;;
        2.7.*) pip install -r requirements_pytorch2.7.1.txt ;;
        *) echo "不支持的 PyTorch 版本: $torch_version" >&2; exit 1 ;;
    esac
fi

## 安装 mmcv（可重复执行：目录已存在则复用，补丁已打过则跳过）
echo "mmcv开始安装"
if [ ! -d mmcv/.git ]; then
    # 目录存在但不是 git 仓库（例如上次克隆失败留下的空目录）：拒绝覆盖，提示手工处理
    if [ -d mmcv ] && [ -n "$(ls -A mmcv 2>/dev/null)" ]; then
        echo "错误: $(pwd)/mmcv 已存在但不是 git 仓库，请删除后重跑" >&2
        exit 1
    fi
    rmdir mmcv 2>/dev/null || true
    git clone -b 1.x https://github.com/open-mmlab/mmcv.git
fi
if [ "$IS_A5" -eq 1 ]; then
    MMCV_PATCH=mmcv_a5.patch
else
    MMCV_PATCH=mmcv.patch
fi
cp "${MMCV_PATCH}" mmcv/
echo "复用已有 mmcv（HEAD: $(git -C mmcv rev-parse --short HEAD 2>/dev/null || echo 非git目录)）"
if git -C mmcv apply --check "${MMCV_PATCH}" 2>/dev/null; then
    git -C mmcv apply "${MMCV_PATCH}"
elif git -C mmcv apply --reverse --check "${MMCV_PATCH}" 2>/dev/null; then
    echo "mmcv 补丁已应用，跳过"
else
    echo "错误: mmcv 补丁无法应用（版本不匹配或工作区有冲突）。" >&2
    echo "      请删除 $(pwd)/mmcv 后重新执行本脚本，避免编译出未适配 NPU 的 mmcv。" >&2
    exit 1
fi
cd mmcv
MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py install
cd ..

## 安装 mmdet（可重复执行）
echo "mmdet开始安装"
if [ ! -d mmdetection/.git ]; then
    if [ -d mmdetection ] && [ -n "$(ls -A mmdetection 2>/dev/null)" ]; then
        echo "错误: $(pwd)/mmdetection 已存在但不是 git 仓库，请删除后重跑" >&2
        exit 1
    fi
    rmdir mmdetection 2>/dev/null || true
    git clone -b v2.28.2 https://github.com/open-mmlab/mmdetection.git
fi
cp mmdet.patch mmdetection/
echo "复用已有 mmdetection（HEAD: $(git -C mmdetection rev-parse --short HEAD 2>/dev/null || echo 非git目录)）"
if git -C mmdetection apply --check mmdet.patch 2>/dev/null; then
    git -C mmdetection apply mmdet.patch
elif git -C mmdetection apply --reverse --check mmdet.patch 2>/dev/null; then
    echo "mmdet 补丁已应用，跳过"
else
    echo "错误: mmdet 补丁无法应用（版本不匹配或工作区有冲突）。" >&2
    echo "      请删除 $(pwd)/mmdetection 后重新执行本脚本。" >&2
    exit 1
fi
cd mmdetection
pip install -e . --no-build-isolation
cd ..

## 仅检出固定版本的上游模型；适配在 migrate_to_ascend/ 运行时生效
echo "模型代码开始准备"
if [ ! -d Sparse4D ]; then
    git clone https://github.com/HorizonRobotics/Sparse4D.git
fi
if [ ! -d Sparse4D/.git ] || [ -n "$(git -C Sparse4D status --porcelain --untracked-files=no)" ]; then
    echo "Sparse4D 不是干净的 Git 工作树，拒绝覆盖" >&2
    exit 1
fi
SPARSE4D_COMMIT=c41df4bbf7bc82490f11ff55173abfcb3fb91425
# Existing or shallow checkouts may not contain the pinned model revision.
if ! git -C Sparse4D cat-file -e "${SPARSE4D_COMMIT}^{commit}" 2>/dev/null; then
    git -C Sparse4D fetch origin "${SPARSE4D_COMMIT}"
fi
git -C Sparse4D checkout --detach "${SPARSE4D_COMMIT}"

## 兼容入口：CI 与历史文档仍按 Sparse4D/test/*.sh 调用，这里把 test/ 拷进源码目录
if [ ! -d test ]; then
    echo "错误: 未找到 $(pwd)/test 目录，无法安装训练入口脚本" >&2
    exit 1
fi
cp -rf test Sparse4D/

## 安装 tcmalloc（openeular 或 ubuntu）；已安装则跳过，保证脚本可重复执行
echo "tcmalloc开始安装"
if [ -f /usr/local/lib/lib/libtcmalloc.so.4 ]; then
    echo "tcmalloc 已安装，跳过编译"
    export LD_PRELOAD=/usr/local/lib/lib/libtcmalloc.so.4
else
    if [ "$SYSTEM" == "openeular" ]; then
    mkdir -p gperftools
    cd gperftools
    wget https://github.com/gperftools/gperftools/releases/download/gperftools-2.16/gperftools-2.16.tar.gz
    tar -zvxf gperftools-2.16.tar.gz
    cd gperftools-2.16
    ./configure --prefix=/usr/local/lib --with-tcmalloc-pagesize=64
    make
    make install
    grep -qx '/usr/local/lib/lib/' /etc/ld.so.conf || echo '/usr/local/lib/lib/' >> /etc/ld.so.conf
    ldconfig
    export LD_LIBRARY_PATH=/usr/local/lib/lib/:$LD_LIBRARY_PATH
    export PATH=/usr/local/lib/bin:$PATH
    if [ -f /usr/local/lib/lib/libtcmalloc.so.4 ]; then
        export LD_PRELOAD=/usr/local/lib/lib/libtcmalloc.so.4
    fi
    else    apt-get update
    apt -y install autoconf
    apt -y install libtool
    git clone https://github.com/libunwind/libunwind.git
    cd libunwind
    autoreconf -i
    ./configure --prefix=/usr/local
    make -j128
    make install
    cd ..
    wget https://github.com/gperftools/gperftools/releases/download/gperftools-2.16/gperftools-2.16.tar.gz
    tar -xf gperftools-2.16.tar.gz && cd gperftools-2.16
    ./configure --prefix=/usr/local/lib --with-tcmalloc-pagesize=64
    make -j128
    make install
    export LD_PRELOAD="$LD_PRELOAD:/usr/local/lib/lib/libtcmalloc.so"
    fi
fi

cd $src_path

echo "全部安装完成"
