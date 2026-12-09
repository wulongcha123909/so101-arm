"""桌面平面 + 像素反投影：把「画面里的一个点」变成「桌面上的真实毫米坐标」。

有了相机内参之后，只要知道桌面平面在相机坐标系里的位置，任意像素都能反投影成
桌面上的 (X, Y) 毫米坐标——不需要机械臂、不需要采点、不需要二次拟合。

桌面平面怎么来：把你的 ChArUco 板**平放在桌面上**，用 solvePnP 求它的位姿，
那块板所在的平面就是桌面平面（板厚几毫米，可以忽略或扣掉）。

用法：
  :: 1) 板子平放在桌面，运行一次（会拍照并保存平面）
  python -m so101_evolve.table_plane --setup --intrinsics D:\\资料库\\tools\\camera_matrix.npy ^
      --dist D:\\资料库\\tools\\dist_coeffs.npy --out runs/calib/table_plane.json

  :: 2) 反投影一个像素
  python -m so101_evolve.table_plane --to-plane 330,250

  :: 3) 量两点距离核验（放把尺子在桌上，点两个刻度）
  python -m so101_evolve.table_plane --measure 300,260 400,300

  :: 4) 自检（合成数据）
  python -m so101_evolve.table_plane --selftest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 5, 7
SQUARE_MM, MARKER_MM = 30.0, 22.0
DICT = cv2.aruco.DICT_5X5_100
BOARD_JSON = Path("runs/calib/board.json")


def board_params() -> dict:
    """优先读 runs/calib/board.json，否则用默认值。

    支持两种板：
      charuco —— 我生成的 ChArUco（DICT_5X5_100，方格+标记）
      grid    —— 常见的 ArUco 网格板（DICT_6X6_50，5x6 个标记）
    """
    if BOARD_JSON.exists():
        try:
            d = json.loads(BOARD_JSON.read_text(encoding="utf-8"))
            d.setdefault("type", "charuco")
            return d
        except json.JSONDecodeError:
            pass
    return {"type": "charuco", "squares_x": SQUARES_X, "squares_y": SQUARES_Y,
            "square_mm": SQUARE_MM, "marker_mm": MARKER_MM}


def _board():
    p = board_params()
    if p.get("type") == "grid":
        return cv2.aruco.GridBoard((int(p["markers_x"]), int(p["markers_y"])),
                                   float(p["marker_mm"]), float(p["sep_mm"]),
                                   cv2.aruco.getPredefinedDictionary(
                                       getattr(cv2.aruco, p.get("dict", "DICT_6X6_50"))))
    return cv2.aruco.CharucoBoard((p["squares_x"], p["squares_y"]),
                                  p["square_mm"], p["marker_mm"],
                                  cv2.aruco.getPredefinedDictionary(DICT))


def _detector():
    board = _board()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if board_params().get("type") == "grid":
        return board, None
    return board, cv2.aruco.CharucoDetector(board, detectorParams=params)


def load_intrinsics(k_path: str, d_path: str) -> tuple[np.ndarray, np.ndarray]:
    k = np.load(k_path).astype(np.float64)
    d = np.load(d_path).astype(np.float64).ravel()
    if k.shape != (3, 3):
        raise SystemExit(f"camera_matrix 应该是 3x3，实际 {k.shape}")
    return k, d


def detect_board_pose(frame_bgr, k: np.ndarray, dist: np.ndarray):
    """返回 (rvec, tvec, 重投影误差px, 角点数) 或 None。支持 charuco / grid 两种板。"""
    cfg = board_params()
    board = _board()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    if cfg.get("type") == "grid":
        adict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.get("dict", "DICT_6X6_50")))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(adict, params)
        small = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = det.detectMarkers(small)
        if ids is None or len(ids) < 4:
            return None
        corners = [c / 2.0 for c in corners]          # 换回原始分辨率
        obj, img = board.matchImagePoints(corners, ids)
        if obj is None or len(obj) < 4:
            return None
        obj = obj.reshape(-1, 3).astype(np.float32)
        img = img.reshape(-1, 2).astype(np.float32)
    else:
        _, detector = _detector()
        corners, ids, _, _ = detector.detectBoard(gray)
        if ids is None or len(ids) < 6:
            return None
        # OpenCV 4.7+ 把 getChessboardCorners() 改名为 getObjPoints()；
        # 保留旧名回退，避免老版本炸。
        _all = (board.getObjPoints() if hasattr(board, "getObjPoints")
                else board.getChessboardCorners())
        obj = np.asarray(_all).reshape(-1, 3)[ids.flatten()].astype(np.float32)
        img = corners.reshape(-1, 2).astype(np.float32)

    ok, rvec, tvec = cv2.solvePnP(obj, img, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return rvec.reshape(3), tvec.reshape(3), err, len(obj)


def plane_from_pose(rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """板子位姿 → 平面 (法向, 平面上一点, 原点到平面距离)。板坐标 z=0 即桌面。"""
    rot, _ = cv2.Rodrigues(rvec)
    normal_cam = rot @ np.array([0.0, 0.0, 1.0])
    return normal_cam, tvec.astype(float), float(np.dot(normal_cam, tvec))


def pixel_to_plane(u: float, v: float, k: np.ndarray, dist: np.ndarray,
                   rvec: np.ndarray, tvec: np.ndarray) -> tuple[float, float, float]:
    """像素 → 桌面平面上的板坐标 (X, Y, 相机到该点距离)。单位与板参数一致（毫米）。"""
    pts = np.array([[[u, v]]], dtype=np.float32)
    und = cv2.undistortPoints(pts, k, dist).reshape(2)
    ray_cam = np.array([und[0], und[1], 1.0])
    rot, _ = cv2.Rodrigues(rvec)
    ray_world = rot.T @ ray_cam          # 转进板坐标系
    origin_world = rot.T @ (tvec.astype(float) - tvec.astype(float))  # 相机原点在板系 = -R^T t
    origin_world = -rot.T @ tvec.astype(float)
    if abs(ray_world[2]) < 1e-9:
        raise ValueError("这条视线和桌面平行，无交点")
    t = -origin_world[2] / ray_world[2]
    p = origin_world + t * ray_world
    dist_cam = float(np.linalg.norm(p - origin_world))
    return float(p[0]), float(p[1]), dist_cam


def snapshot(path: str, index: int = 0) -> int:
    """只拍一张存下来，不做任何检测——用来诊断"画面里到底有什么"。"""
    from .camera import Camera

    with Camera(index) as cam:
        frame = cam.grab(warmup=10)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    h, w = frame.shape[:2]
    print(f"已保存 {out}（{w}x{h}）")
    print("把这张图发给我，我能看出：板子在不在画面里、多大、虚不虚、反不反光。")
    return 0


def debug(index: int = 0) -> int:
    """实时预览 + 检测叠加：直接看到标记有没有被识别。"""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"打不开相机 index={index}")
    board, detector = _detector()
    p = board_params()
    is_grid = p.get("type") == "grid"
    print(f"检测器按这块板配置：{p.get('type')}  "
          + (f"{p['markers_x']}x{p['markers_y']} 个标记，边长 {p['marker_mm']}mm，"
             f"间隔 {p['sep_mm']}mm" if is_grid else
             f"{p['squares_x']}x{p['squares_y']} 格，方格 {p['square_mm']}mm，标记 {p['marker_mm']}mm"))
    print("（打印的板子必须和这个参数一致，否则识别不到或角点坐标全错）")
    dict_name = p.get("dict", "DICT_6X6_50") if is_grid else "DICT_5X5_100"
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    aruco_params = cv2.aruco.DetectorParameters()
    aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    aruco_det = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    print(f"字典 {dict_name}；观察窗口：markers 数 > 0 说明标记能识别")
    print("按 Esc 退出")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) if is_grid else gray
        mk, mids, _ = aruco_det.detectMarkers(small)
        n_mk = 0 if mids is None else len(mids)
        if is_grid:
            n_cor = n_mk * 4          # 网格板：每个 marker 4 个角点
        else:
            corners, ids, _, _ = detector.detectBoard(gray)
            n_cor = 0 if ids is None else len(ids)
        vis = frame.copy()
        if n_mk:
            drawn = [c / 2.0 for c in mk] if is_grid else mk
            cv2.aruco.drawDetectedMarkers(vis, drawn, mids)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        color = (0, 255, 0) if n_cor >= 8 else (0, 165, 255) if n_mk else (0, 0, 255)
        cv2.putText(vis, f"markers={n_mk} points={n_cor} sharpness={blur:.0f}",
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
        if not n_mk:
            cv2.putText(vis, "no markers: board in frame? focus? glare? wrong board type?",
                        (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if blur < 100:
            cv2.putText(vis, "image looks soft (sharpness<100)", (8, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imshow("board debug", vis)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0


def verify(args) -> int:
    """自动核验：把检测到的每个标记中心反投影到桌面，和它的真实坐标比。

    这是最硬的核验——板子自己就是标尺，30 个点全参与，不用手点、不靠猜。
    """
    cfg = board_params()
    if cfg.get("type") != "grid":
        print("--verify 目前只支持 grid 板（用标记中心做真值）")
        return 2
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"读不到 {args.image}")
    else:
        from .camera import Camera
        with Camera(int(json.loads(Path(args.config).read_text(encoding="utf-8"))
                       .get("vision", {}).get("camera_index", 0))) as cam:
            img = cam.grab(warmup=10)

    k, dist = load_intrinsics(args.intrinsics, args.dist)
    hit = detect_board_pose(img, k, dist)
    if hit is None:
        print("没检测到板子")
        return 2
    rvec, tvec, err, n = hit

    board = _board()
    adict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.get("dict", "DICT_6X6_50")))
    det = cv2.aruco.ArucoDetector(adict, cv2.aruco.DetectorParameters())
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2,
                       interpolation=cv2.INTER_CUBIC)
    corners, ids, _ = det.detectMarkers(small)
    if ids is None:
        print("没检测到标记")
        return 2

    obj = board.getObjPoints()
    errs = []
    for c, i in zip(corners, ids.flatten()):
        center_px = c.reshape(4, 2).mean(axis=0) / 2.0
        nominal = obj[int(i)].reshape(4, 3).mean(axis=0)
        X, Y, _ = pixel_to_plane(float(center_px[0]), float(center_px[1]), k, dist, rvec, tvec)
        errs.append(float(np.hypot(X - nominal[0], Y - nominal[1])))
    errs = np.array(errs)
    print(f"\n板类型 {cfg['type']}，标记 {len(errs)} 个，solvePnP 重投影 {err:.2f}px")
    print(f"反投影到桌面的位置误差：RMS {np.sqrt((errs**2).mean()):.2f}mm  "
          f"最大 {errs.max():.2f}mm  中位 {np.median(errs):.2f}mm")
    print(f"距离相机 {np.linalg.norm(tvec):.0f}mm")
    ok = errs.max() < 3.0
    print("✅ 通过（最大误差 < 3mm）" if ok else
          "⚠ 偏大：板子可能翘边、打印变形，或 --marker-mm 量错了")
    return 0 if ok else 2


def viewable_polygon(cal: dict) -> list[tuple[float, float]]:
    """相机画面四角**投影到桌面**得到的四边形（板坐标 mm）。

    这才是"相机看得见多大一块桌面"，不是标定板的范围。
    实测：板只有 141.5×173.5mm，但相机看得见 X −357..545 / Y −178..406。
    用板框当边界会把明明在视野里的块判成"板外"。
    """
    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])
    w, h = cal.get("image_size", [640, 480])
    poly = []
    for u, v in ((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)):
        r = pixel_to_plane(float(u), float(v), k, dist, rvec, tvec)
        if r is None:
            return []
        poly.append((float(r[0]), float(r[1])))
    return poly


def in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """点是否在凸四边形内（同侧法判定）。poly 为空时视为"不知道"→返回 True。"""
    if len(poly) < 3:
        return True
    sign = 0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (x2 - x1) * (float(y) - y1) - (y2 - y1) * (float(x) - x1)
        if abs(cross) < 1e-9:
            continue
        s = 1 if cross > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False
    return True


def project_point(cal: dict, X: float, Y: float) -> tuple[float, float] | None:
    """板坐标 (X,Y) → 像素。用保存的平面位姿投影，超出画面返回 None。"""
    import cv2 as _cv2

    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])
    px, _ = _cv2.projectPoints(np.array([[[X, Y, 0.0]]], dtype=np.float32),
                               rvec, tvec, k, dist)
    u, v = (float(x) for x in px.reshape(2))
    w, h = cal.get("image_size", [640, 480])
    if not (0 <= u < w and 0 <= v < h):
        return None
    return u, v


def make_map(args) -> int:
    """拍一张，把每个标记的板坐标标在图上，存成图片方便对照。"""
    import cv2 as _cv2

    from .camera import Camera

    cal = _load_plane(args.plane)
    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])
    cfg = board_params()
    if cfg.get("type") != "grid":
        print("--map 目前支持 grid 板")
        return 2

    vision = json.loads(Path(args.config).read_text(encoding="utf-8")).get("vision", {})
    with Camera(int(vision.get("camera_index", 0))) as cam:
        frame = cam.grab(warmup=8)
    vis = frame.copy()
    board = _board()
    obj = board.getObjPoints()
    for idx, corners in enumerate(obj):
        c = corners.reshape(4, 3).mean(axis=0)
        px = project_point(cal, float(c[0]), float(c[1]))
        if px is None:
            continue
        u, v = int(px[0]), int(px[1])
        _cv2.putText(vis, f"{c[0]:.0f},{c[1]:.0f}", (u - 24, v + 5),
                     _cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        _cv2.putText(vis, f"{c[0]:.0f},{c[1]:.0f}", (u - 24, v + 5),
                     _cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    out = Path(args.map)
    out.parent.mkdir(parents=True, exist_ok=True)
    _cv2.imwrite(str(out), vis)
    print(f"→ {out}")
    print("图上黄色小字就是那个位置的板坐标 (X,Y) 毫米。拿它去 --pick-place 用。")
    return 0


def click_coord(args) -> int:
    """弹窗，点哪里就打印哪里的板坐标。日常最顺手。"""
    import cv2 as _cv2

    from .camera import Camera

    cal = _load_plane(args.plane)
    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])
    vision = json.loads(Path(args.config).read_text(encoding="utf-8")).get("vision", {})
    with Camera(int(vision.get("camera_index", 0))) as cam:
        frame = cam.grab(warmup=8)
    vis = frame.copy()
    clicks: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == _cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    win = "click to get board coords"
    _cv2.imshow(win, vis)
    _cv2.setMouseCallback(win, on_mouse)
    print("在窗口里点目标位置 → 打印板坐标；右键撤销；按 Esc 结束。")
    drawn = 0
    while True:
        if len(clicks) > drawn:
            for (u, v) in clicks[drawn:]:
                X, Y, _ = pixel_to_plane(float(u), float(v), k, dist, rvec, tvec)
                print(f"  像素 ({u},{v}) → 板坐标 X={X:.1f}  Y={Y:.1f} mm")
                _cv2.drawMarker(vis, (u, v), (0, 255, 0), _cv2.MARKER_CROSS, 24, 2)
                _cv2.putText(vis, f"{X:.0f},{Y:.0f}", (u + 8, v - 8),
                             _cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            drawn = len(clicks)
            _cv2.imshow(win, vis)
        key = _cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        if key == 0 and _cv2.getWindowProperty(win, _cv2.WND_PROP_VISIBLE) < 1:
            break
    _cv2.destroyAllWindows()
    return 0


def setup(args) -> int:
    from .camera import Camera

    k, dist = load_intrinsics(args.intrinsics, args.dist)
    vision = json.loads(Path(args.config).read_text(encoding="utf-8")).get("vision", {}) \
        if Path(args.config).exists() else {}
    with Camera(int(vision.get("camera_index", 0))) as cam:
        frame = cam.grab(warmup=8)
    h, w = frame.shape[:2]
    warnings = []
    if abs(k[0, 2] - w / 2) > 0.05 * w:
        warnings.append(f"cx={k[0,2]:.0f} 与画面中心 {w/2:.0f} 差得较多")
    if abs(k[1, 2] - h / 2) > 0.10 * h:
        warnings.append(f"cy={k[1,2]:.0f} 与画面中心 {h/2:.0f} 差 {abs(k[1,2]-h/2):.0f}px——"
                        f"内参可能是在别的分辨率下标的")
    hit = detect_board_pose(frame, k, dist)
    if hit is None:
        print(f"画面 {w}x{h}，没找到标定板。")
        print("先跑 --debug 看实时叠加：markers 数 > 0 说明板子能被看见；")
        print("再跑 --snapshot runs/calib/view.jpg 把画面存下来发给对方看。")
        # 顺便给出这条内参对应的预期分辨率，判断是否分辨率不匹配
        print(f"内参隐含的像主点 ({k[0,2]:.0f},{k[1,2]:.0f})："
              f"若标定时的分辨率不是 {w}x{h}，内参必须按比例缩放，否则所有几何都错。")
        return 2
    rvec, tvec, err, n = hit
    normal, point, d0 = plane_from_pose(rvec, tvec)
    tilt = np.degrees(np.arccos(abs(normal[2]) / np.linalg.norm(normal)))
    print(f"\n检测到 {n} 个角点，solvePnP 重投影误差 {err:.2f}px")
    print(f"板中心距离相机 {np.linalg.norm(tvec):.1f}mm")
    print(f"板法向与相机光轴夹角 {tilt:.1f}°（平放桌面应接近 0-15°）")
    for wmsg in warnings:
        print(f"⚠ {wmsg}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"intrinsics": {"k": k.tolist(), "dist": dist.tolist()},
               "board": board_params(),
               "rvec": rvec.tolist(), "tvec": tvec.tolist(),
               "reproj_px": err, "tilt_deg": float(tilt),
               "image_size": [w, h], "warnings": warnings}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"→ {out}")
    if err > 2.0:
        print("⚠ 重投影误差偏大：板子可能不平（翘边）或有反光")
        return 2
    print("✅ 平面已保存。下一步用 --measure 量一段已知距离核验。")
    return 0


def _load_plane(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"没有 {p}，先跑 --setup")
    return json.loads(p.read_text(encoding="utf-8"))


def to_plane(args) -> int:
    cal = _load_plane(args.plane)
    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])
    u, v = (float(x) for x in args.to_plane.split(","))
    X, Y, d = pixel_to_plane(u, v, k, dist, rvec, tvec)
    print(f"像素 ({u:.0f},{v:.0f}) → 桌面坐标 X={X:.1f}mm Y={Y:.1f}mm（距相机 {d:.0f}mm）")
    return 0


def measure(args) -> int:
    cal = _load_plane(args.plane)
    k = np.asarray(cal["intrinsics"]["k"])
    dist = np.asarray(cal["intrinsics"]["dist"])
    rvec = np.asarray(cal["rvec"])
    tvec = np.asarray(cal["tvec"])

    # 支持两种写法：
    #   --measure 200,300,400,300          （四个数，最方便）
    #   --measure 200,300 --measure2 400,300
    nums = [float(x) for x in args.measure.replace(" ", ",").split(",") if x.strip()]
    if len(nums) == 4:
        u1, v1, u2, v2 = nums
    elif len(nums) == 2 and args.measure2:
        u2, v2 = (float(x) for x in args.measure2.split(","))
        u1, v1 = nums
    else:
        print("用法：--measure 200,300,400,300 --truth 140")
        print("      （依次是 点1_u,点1_v, 点2_u,点2_v）")
        return 2

    a = pixel_to_plane(u1, v1, k, dist, rvec, tvec)
    b = pixel_to_plane(u2, v2, k, dist, rvec, tvec)
    d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    print(f"点1 ({u1:.0f},{v1:.0f}) → 桌面 ({a[0]:.1f},{a[1]:.1f}) mm")
    print(f"点2 ({u2:.0f},{v2:.0f}) → 桌面 ({b[0]:.1f},{b[1]:.1f}) mm")
    print(f"两点在桌面上相距 {d:.1f}mm")
    if args.truth:
        err = d - args.truth
        print(f"真值 {args.truth:.1f}mm → 误差 {err:+.1f}mm ({err / args.truth * 100:+.2f}%)")
        return 0 if abs(err) < 0.03 * args.truth else 2
    return 0


def selftest() -> int:
    """合成：已知板位姿 → 投影角点 → 反投影，检查能否回到板坐标。"""
    board = _board()
    _all = (board.getObjPoints() if hasattr(board, "getObjPoints")
            else board.getChessboardCorners())
    obj = np.asarray(_all).reshape(-1, 3).astype(np.float32)
    k = np.array([[420.0, 0, 320.0], [0, 418.0, 259.0], [0, 0, 1.0]])
    dist = np.array([-0.346, 0.154, -0.0008, -0.0006, -0.037])
    rvec = np.array([0.15, -0.1, 0.02])
    tvec = np.array([10.0, -20.0, 520.0])
    proj, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
    px = proj.reshape(-1, 2)
    worst = 0.0
    for (x, y, _), (u, v) in zip(obj, px):
        X, Y, _ = pixel_to_plane(float(u), float(v), k, dist, rvec, tvec)
        worst = max(worst, float(np.hypot(X - x, Y - y)))
    print(f"  反投影往返最大误差 {worst:.3f}mm（应 < 0.5mm）")
    ok = worst < 0.5
    print(f"  {'✅ 反投影管线正确' if ok else '❌ 反投影有误'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="so101_evolve.table_plane",
                                 description="桌面平面 + 像素反投影成真实毫米坐标")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--intrinsics", default="D:\\资料库\\tools\\camera_matrix.npy")
    ap.add_argument("--dist", default="D:\\资料库\\tools\\dist_coeffs.npy")
    ap.add_argument("--plane", default="runs/calib/table_plane.json")
    ap.add_argument("--out", default=None, help="--setup 的输出路径，默认同 --plane")
    ap.add_argument("--setup", action="store_true", help="板子平放桌面，拍一张求平面")
    ap.add_argument("--to-plane", default=None, help="像素 u,v → 桌面毫米坐标")
    ap.add_argument("--measure", default=None,
                    help="两个点，写四个数：u1,v1,u2,v2（如 200,300,400,300）")
    ap.add_argument("--measure2", default=None, help="（可选）第二个点 u,v，老写法")
    ap.add_argument("--truth", type=float, default=None, help="两点真实距离（mm），用于核验")
    ap.add_argument("--verify", action="store_true",
                    help="自动核验：用板上的标记中心做真值，量反投影误差（推荐）")
    ap.add_argument("--image", default=None, help="配合 --verify：用一张已有照片，不开相机")
    ap.add_argument("--map", default=None,
                    help="生成带板坐标标注的图片，如 runs/calib/board_map.jpg")
    ap.add_argument("--click-coord", action="store_true",
                    help="弹窗点一下，打印该点的板坐标（日常最顺手）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--snapshot", default=None, help="只拍一张存下来（诊断用），如 runs/calib/view.jpg")
    ap.add_argument("--debug", action="store_true", help="实时预览 + 检测叠加，看标记能不能被识别")
    ap.add_argument("--board-type", choices=["charuco", "grid"], default=None,
                    help="板子类型：charuco（我生成的）或 grid（普通 ArUco 网格板）")
    ap.add_argument("--markers-x", type=int, default=None, help="grid：列数")
    ap.add_argument("--markers-y", type=int, default=None, help="grid：行数")
    ap.add_argument("--marker-mm", type=float, default=None, help="grid：单个标记边长(mm)")
    ap.add_argument("--sep-mm", type=float, default=None, help="grid：标记之间的间隔(mm)")
    ap.add_argument("--dict", default=None, help="grid：字典名，如 DICT_6X6_50")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    # 板子参数：命令行给了就写进 board.json，之后所有命令都用它
    if args.board_type:
        cfg = board_params()
        cfg["type"] = args.board_type
        if args.board_type == "grid":
            for key, val in (("markers_x", args.markers_x), ("markers_y", args.markers_y),
                             ("marker_mm", args.marker_mm), ("sep_mm", args.sep_mm),
                             ("dict", args.dict)):
                if val is not None:
                    cfg[key] = val
            missing = [k for k in ("markers_x", "markers_y", "marker_mm", "sep_mm")
                       if k not in cfg]
            if missing:
                print(f"grid 板还缺参数：{missing}")
                print("例如：--board-type grid --markers-x 5 --markers-y 6 "
                      "--marker-mm 32 --sep-mm 10 --dict DICT_6X6_50")
                return 2
        BOARD_JSON.parent.mkdir(parents=True, exist_ok=True)
        BOARD_JSON.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"板子参数已写入 {BOARD_JSON}: {cfg}")

    if args.snapshot:
        return snapshot(args.snapshot)
    if args.debug:
        return debug()
    if args.setup:
        if not args.out:
            args.out = args.plane
        return setup(args)
    if args.to_plane:
        return to_plane(args)
    if args.verify:
        return verify(args)
    if args.map:
        return make_map(args)
    if args.click_coord:
        return click_coord(args)
    if args.measure:
        return measure(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
