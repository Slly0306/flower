# -*- coding: utf-8 -*-
"""
CV-1 花卉图像分类系统 —— Flask Web 后端
=======================================
对应老师演示系统的五大模块：
  数据管理 / 模型配置 / 训练管理 / 模型管理 / 推理预测

启动：python app.py  （默认 http://127.0.0.1:5000）
"""

import json
import os
import re
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

from core import config as C
from core import data_manager as dm
from core.inferencer import inferencer
from core.models import model_card_info
from core.trainer import train_manager

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 单张上传上限 32MB


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _safe_name(name: str, default: str = "flower_model") -> str:
    """清洗模型文件名，保留中英文/数字/下划线/短横线，防止路径穿越。"""
    name = (name or "").strip()
    name = re.sub(r"[\\/:*?\"<>|\s]+", "_", name)
    # 仅去除首尾的点（拦截 "." / ".." 等），保留合法下划线，
    # 否则自动保存的 _last_trained.pth 会被误删首字符而无法加载/删除。
    name = name.strip(".")
    return name or default


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def _allowed_thumb(path_str: str):
    """缩略图/样本图只允许访问数据集目录与上传目录内的文件。"""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    roots = [C.DEFAULT_DATASET_DIR, C.DATA_DIR, C.UPLOAD_DIR, C.RAW_DIR]
    for r in roots:
        try:
            if _is_within(p, r):
                return p
        except Exception:
            continue
    return None


def _write_sidecar(model_path: Path, payload: dict):
    """为模型文件写一个同名 .meta.json，列表页无需加载权重即可显示信息。"""
    meta = {k: v for k, v in payload.items() if k != "model_state"}
    sidecar = model_path.with_suffix(model_path.suffix + ".meta.json")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")


def _model_file_info(p: Path):
    info = {
        "filename": p.name,
        "size_mb": round(p.stat().st_size / 1024 / 1024, 2),
        "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "kind": p.suffix.lower().lstrip("."),
        "model_name": None,
        "best_acc": None,
        "test_acc": None,
        "saved_at": None,
    }
    sidecar = p.with_suffix(p.suffix + ".meta.json")
    if sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            info["model_name"] = meta.get("model_name")
            info["best_acc"] = meta.get("best_acc")
            info["test_acc"] = meta.get("test_acc")
            info["saved_at"] = meta.get("saved_at")
        except Exception:
            pass
    return info


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------
@app.route("/api/status", methods=["GET"])
def api_status():
    dataset = dm.get_state()["dataset"]
    split = dm.get_state()["split"]
    return jsonify({
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "device": "CUDA" if torch.cuda.is_available() else "CPU",
        "flask_version": __import__("flask").__version__,
        "dataset_root": dm.get_state()["dataset_root"],
        "dataset_total": dataset["total"] if dataset else 0,
        "dataset_found": bool(dataset and dataset.get("found")),
        "split": split,
        "active_model": inferencer.active_info(),
        "training_status": train_manager.get_state()["status"],
    })


# ---------------------------------------------------------------------------
# 模型配置
# ---------------------------------------------------------------------------
@app.route("/api/models", methods=["GET"])
def api_models():
    return jsonify({"cards": model_card_info()})


# ---------------------------------------------------------------------------
# 数据管理
# ---------------------------------------------------------------------------
@app.route("/api/data/state", methods=["GET"])
def api_data_state():
    return jsonify(dm.get_state())


@app.route("/api/data/load", methods=["POST"])
def api_data_load():
    body = request.get_json(force=True, silent=True) or {}
    root = (body.get("path") or "").strip()
    if not root:
        return jsonify({"ok": False, "message": "请输入数据集根目录路径。"}), 400
    scan = dm.load_dataset(root)
    return jsonify({"ok": scan["found"], "dataset": scan, "message": scan["message"]})


@app.route("/api/data/split", methods=["POST"])
def api_data_split():
    body = request.get_json(force=True, silent=True) or {}
    try:
        result = dm.make_split(
            train_ratio=float(body.get("train", 0.70)),
            val_ratio=float(body.get("val", 0.15)),
            test_ratio=float(body.get("test", 0.15)),
            batch_size=int(body.get("batch_size", 16)),
        )
        return jsonify({"ok": True, "split": result})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)}), 400


@app.route("/api/data/augment", methods=["POST"])
def api_data_augment():
    body = request.get_json(force=True, silent=True) or {}
    aug = dm.update_augment(body.get("augment", body))
    return jsonify({"ok": True, "augment": aug})


@app.route("/api/thumb", methods=["GET"])
def api_thumb():
    path = request.args.get("path", "")
    p = _allowed_thumb(path)
    if p is None:
        return jsonify({"ok": False, "message": "非法或不存在的图片路径"}), 404
    return send_file(str(p))


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(str(C.UPLOAD_DIR), filename)


# ---------------------------------------------------------------------------
# 训练管理
# ---------------------------------------------------------------------------
@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    cfg = request.get_json(force=True, silent=True) or {}
    ok, msg = train_manager.start(cfg, resume=False)
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)


@app.route("/api/train/resume", methods=["POST"])
def api_train_resume():
    body = request.get_json(force=True, silent=True) or {}
    ok, msg = train_manager.start(body, resume=True)
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    ok = train_manager.stop()
    return jsonify({"ok": ok, "message": "已发送停止请求" if ok else "当前没有运行中的训练"})


@app.route("/api/train/state", methods=["GET"])
def api_train_state():
    return jsonify(train_manager.get_state())


@app.route("/api/train/checkpoint", methods=["DELETE"])
def api_train_delete_ckpt():
    train_manager.delete_checkpoint()
    return jsonify({"ok": True, "message": "Checkpoint 已删除"})


@app.route("/api/history", methods=["GET"])
def api_history():
    if C.LAST_HISTORY_FILE.exists():
        return jsonify(json.loads(C.LAST_HISTORY_FILE.read_text(encoding="utf-8")))
    return jsonify(dm and {"train_loss": [], "train_acc": [], "val_loss": [],
                           "val_acc": [], "lr": []})


# ---------------------------------------------------------------------------
# 模型管理
# ---------------------------------------------------------------------------
@app.route("/api/model-files", methods=["GET"])
def api_model_files():
    files = []
    for p in sorted(C.MODELS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file() and p.suffix.lower() in (".pth", ".onnx"):
            files.append(_model_file_info(p))
    return jsonify({"files": files})


@app.route("/api/model-files/save", methods=["POST"])
def api_model_save():
    body = request.get_json(force=True, silent=True) or {}
    name = _safe_name(body.get("name", "flower_model"))
    target = C.MODELS_DIR / f"{name}.pth"

    # 优先保存本次训练的模型；否则保存当前已加载的推理模型
    model = getattr(train_manager, "last_model", None)
    cfg = getattr(train_manager, "last_cfg", None)
    if model is None and inferencer.model is not None:
        model = inferencer.model
        cfg = {"model": inferencer.model_name}
    if model is None:
        return jsonify({"ok": False, "message": "当前没有可保存的模型，请先完成一次训练或加载模型。"}), 400

    payload = {
        "format": "flower-web-v1",
        "model_name": (cfg or {}).get("model", inferencer.model_name or "custom_cnn"),
        "class_names": C.CLASS_NAMES,
        "model_state": model.state_dict(),
        "best_acc": getattr(train_manager, "last_best_acc", None),
        "test_acc": getattr(train_manager, "last_test_acc", None),
        "config": cfg or {},
        "saved_at": _now_str(),
    }
    torch.save(payload, target)
    _write_sidecar(target, payload)
    return jsonify({"ok": True, "message": f"模型已保存为 {target.name}", "filename": target.name})


@app.route("/api/model-files/export-onnx", methods=["POST"])
def api_model_export_onnx():
    body = request.get_json(force=True, silent=True) or {}
    name = _safe_name(body.get("name", "flower_model"))
    target = C.MODELS_DIR / f"{name}.onnx"

    model = getattr(train_manager, "last_model", None)
    model_name = getattr(train_manager, "last_cfg", {}).get("model") if getattr(train_manager, "last_cfg", None) else None
    if model is None and inferencer.model is not None:
        model = inferencer.model
        model_name = inferencer.model_name
    if model is None:
        return jsonify({"ok": False, "message": "当前没有可导出的模型，请先训练或加载模型。"}), 400

    try:
        model.eval()
        dummy = torch.randn(1, 3, C.IMG_SIZE, C.IMG_SIZE)
        with torch.no_grad():
            try:
                torch.onnx.export(
                    model, dummy, str(target),
                    input_names=["input"], output_names=["output"],
                    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                    opset_version=17, dynamo=False,
                )
            except TypeError:
                torch.onnx.export(
                    model, dummy, str(target),
                    input_names=["input"], output_names=["output"],
                    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                    opset_version=17,
                )
        _write_sidecar(target, {"format": "onnx", "model_name": model_name,
                               "saved_at": _now_str()})
        return jsonify({"ok": True, "message": f"ONNX 模型已导出：{target.name}",
                        "filename": target.name, "size_mb": round(target.stat().st_size / 1024 / 1024, 2)})
    except Exception as e:
        return jsonify({"ok": False, "message": f"ONNX 导出失败：{type(e).__name__}: {e}"}), 500


@app.route("/api/model-files/load", methods=["POST"])
def api_model_load():
    body = request.get_json(force=True, silent=True) or {}
    filename = _safe_name(body.get("filename", ""))
    path = C.MODELS_DIR / filename
    if not path.exists() or path.suffix.lower() != ".pth":
        return jsonify({"ok": False, "message": "模型文件不存在或不是 .pth 文件。"}), 404
    try:
        info = inferencer.load_file(str(path))
        return jsonify({"ok": True, "message": f"已加载 {filename}", "info": info})
    except Exception as e:
        return jsonify({"ok": False, "message": f"加载失败：{e}"}), 500


@app.route("/api/model-files/<path:filename>", methods=["DELETE"])
def api_model_delete(filename):
    filename = _safe_name(filename)
    path = C.MODELS_DIR / filename
    if not path.exists():
        return jsonify({"ok": False, "message": "文件不存在。"}), 404
    path.unlink()
    sidecar = path.with_suffix(path.suffix + ".meta.json")
    if sidecar.exists():
        sidecar.unlink()
    if inferencer.model_file == filename:
        inferencer.model = None
        inferencer.model_file = None
    return jsonify({"ok": True, "message": f"已删除 {filename}"})


@app.route("/api/model-files/download/<path:filename>", methods=["GET"])
def api_model_download(filename):
    filename = _safe_name(filename)
    path = C.MODELS_DIR / filename
    if not path.exists():
        return jsonify({"ok": False, "message": "文件不存在。"}), 404
    return send_file(str(path), as_attachment=True, download_name=filename)


# ---------------------------------------------------------------------------
# 推理预测
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify({"ok": False, "message": "未收到图片文件。"}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in C.ALLOWED_EXTENSIONS:
        return jsonify({"ok": False, "message": "仅支持 JPG / PNG / BMP / WEBP 格式。"}), 400

    save_name = f"{uuid.uuid4().hex}{ext}"
    save_path = C.UPLOAD_DIR / save_name
    f.save(str(save_path))

    try:
        result = inferencer.predict(str(save_path), topk=5)
        result["image_url"] = f"/uploads/{save_name}"
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "message": f"预测失败：{type(e).__name__}: {e}"}), 500


@app.route("/api/predict-path", methods=["POST"])
def api_predict_path():
    """对数据集内的样本图片直接预测（供“试试示例图片”使用）。"""
    body = request.get_json(force=True, silent=True) or {}
    path = body.get("path", "")
    p = _allowed_thumb(path)
    if p is None:
        return jsonify({"ok": False, "message": "图片路径不合法。"}), 400
    try:
        result = inferencer.predict(str(p), topk=5)
        result["image_url"] = f"/api/thumb?path={p.as_posix()}"
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "message": f"预测失败：{type(e).__name__}: {e}"}), 500


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
def _open_browser(url):
    try:
        webbrowser.open(url)
    except Exception:
        pass


if __name__ == "__main__":
    dm.load_persisted_state()

    # 启动即自动加载默认权重，打开页面即可演示推理（加载失败不阻断服务启动）
    try:
        _auto = inferencer.load_default()
        if _auto:
            print(f"[模型] 已自动加载默认推理模型：{_auto.get('file')} "
                  f"(best_val={_auto.get('best_acc')}, test_acc={_auto.get('test_acc')})")
    except Exception as _e:  # noqa: BLE001
        print(f"[模型] 启动自动加载跳过：{_e}")

    # 端口占用时自动顺延
    import socket
    port = 5000
    for candidate in (5000, 5001, 5050, 8000):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", candidate))
                port = candidate
                break
            except OSError:
                continue

    url = f"http://127.0.0.1:{port}"
    print("=" * 64)
    print("  CV-1 花卉图像分类系统已启动")
    print(f"  请在浏览器打开：{url}")
    print("  关闭本窗口即可停止服务")
    print("=" * 64)
    threading_timer = __import__("threading").Timer(1.2, _open_browser, args=(url,))
    threading_timer.daemon = True
    threading_timer.start()

    app.run(host="127.0.0.1", port=port, threaded=True, debug=False, use_reloader=False)
