"""Find the screen in the photo and undo the perspective."""
import cv2
import numpy as np


def order_corners(pts):
    """Top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
    return np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]],
                    np.float32)


def find_screen(white_photo):
    """Corners of the brightest large quadrilateral in the white photo."""
    grey = cv2.GaussianBlur(cv2.cvtColor(white_photo, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    _, mask = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("no bright screen found; pass the corners by hand")
    # The hull bridges notches where a crack reaches the edge.
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if cv2.contourArea(hull) < 0.05 * grey.size:
        raise ValueError("screen too small in the photo; move closer")
    quad = None
    for eps in np.linspace(0.01, 0.1, 40):
        quad = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(quad) <= 4:
            break
    if quad is None or len(quad) != 4:
        raise ValueError("screen outline is not a quadrilateral; pass the corners by hand")
    return _refine(grey, order_corners(quad))


def _refine(grey, quad, reach=10, samples=200):
    """Fit a robust line to the brightness edge along each side."""
    level = 0.5 * np.median(grey[cv2.fillConvexPoly(np.zeros_like(grey), quad.astype(int), 1) > 0])
    centre, lines = quad.mean(0), []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        n = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)
        if np.dot(n, a - centre) < 0:
            n = -n
        t = np.linspace(0.05, 0.95, samples)[:, None]
        offs = np.arange(-reach, reach + 0.25, 0.25)
        p = (a + t * (b - a))[:, None] + offs[None, :, None] * n
        prof = cv2.remap(grey, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR)
        good = (prof[:, 0] > level) & (prof[:, -1] < level)
        if good.sum() < 20:
            return quad
        first = (prof[good] < level).argmax(1)
        edge = p[good, first].astype(np.float32)
        lines.append(cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    out = []
    for i in range(4):
        (vx, vy, x, y), (ux, uy, p, q) = lines[i - 1], lines[i]
        s = np.linalg.solve([[vx, -ux], [vy, -uy]], [p - x, q - y])
        out.append([x + s[0] * vx, y + s[0] * vy])
    return np.array(out, np.float32)


def rectify(photo, corners, panel_size, scale=4):
    """Warp to a straight view, then average down to one value per cell."""
    w, h = panel_size
    W, H = w * scale, h * scale
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32) - 0.5
    M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    flat = cv2.warpPerspective(photo, M, (W, H), flags=cv2.INTER_LINEAR)
    return cv2.resize(flat, (w, h), interpolation=cv2.INTER_AREA)
