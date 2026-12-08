# -*- coding: utf-8 -*-
"""单个纵向小窗口：绘制点线图，支持时间柱点击显示悬浮窗。

时间轴由 ChartWin 中的共享 ChartModel 决定（show_days / offset），
因此多个 sub_win 之间天然对齐。
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..business.chart_model import Series
from ..business.data_store import (
    CLOSE_COLUMN,
    ENCLOSE_LABEL_COLUMN,
    HIGH_COLUMN,
    HOLDING_COLUMN,
    JUMP_LABEL_COLUMN,
    LOW_COLUMN,
    OL_LABEL_COLUMN,
    PEAK_LABEL_COLUMN,
)
from .chart_utils import calc_ticks, format_tick, series_range, short_date

# 布局常量
MARGIN_LEFT = 64
MARGIN_RIGHT = 64
AXIS_BAND = 24          # 底部时间轴高度
MIN_HEIGHT = 170

# 顶部标题行与图例行高度（图例不足一行时自动换行并动态扩展顶部高度）
TITLE_ROW_H = 20
LEGEND_ROW_H = 18
LEGEND_PAD = 6

# 颜色
COLOR_BG = QColor("#1e1e1e")
COLOR_GRID = QColor("#2e2e36")
COLOR_AXIS = QColor("#6b6b76")
COLOR_TEXT = QColor("#d8d8d8")

# 绘制点数过多时的阈值（超过则关闭抗锯齿、不画数据点标记）
DENSE_THRESHOLD = 400

# 峰值标签固定大小（不受缩放影响）
PEAK_LABEL_SIZE = 14.0

# 需绘制的峰值标签：仅绘制 T（Top）/ B（Bottom），忽视 N（None）标签
PEAK_LABELS_DRAWN = ("T", "B")

# 跳开标签：仅绘制 I（跳涨）/ D（跳跌）；始终绘制在峰值标签上方，避免同日重叠
JUMP_LABELS_DRAWN = ("I", "D")
JUMP_LABEL_COLORS = {"I": QColor("#f58231"), "D": QColor("#4363d8")}
# 包围标签：仅绘制 R（阳包阴）/ G（阴包阳）；绘制在跳开标签上方
ENCLOSE_LABELS_DRAWN = ("R", "G")
ENCLOSE_LABEL_COLORS = {"R": QColor("#911eb4"), "G": QColor("#008080")}
# 一字板标签：仅绘制 Y；绘制在最上层
OL_LABELS_DRAWN = ("Y",)
OL_LABEL_COLORS = {"Y": QColor("#f032e6")}
# 峰值标签颜色：T 红 / B 绿
PEAK_LABEL_COLORS = {"T": QColor("#e6194b"), "B": QColor("#3cb44b")}
# 标签之间的垂直间隙
LABEL_STACK_GAP = 2.0


def label_stack_tops(bottom: float, top_limit: float, size: float,
                     has_peak: bool, has_jump: bool, has_enclose: bool = False,
                     has_ol: bool = False, gap: float = LABEL_STACK_GAP
                     ) -> tuple[float | None, float | None, float | None,
                                float | None]:
    """计算同一交易日各标签的顶边 y 坐标。

    层级（自下而上）：收盘价 → 峰值 → 跳开 → 包围 → 一字板(OL)。
    - bottom：标签列底边（收盘价上方 3px 处）
    - top_limit：绘图区上边界；所需高度超出时，所有标签整体下移
    返回 (peak_top, jump_top, enclose_top, ol_top)；对应标签不存在时为 None。
    保证同时存在时不重叠：上层顶边 + size + gap <= 下层顶边。
    """
    flags = (bool(has_peak), bool(has_jump), bool(has_enclose), bool(has_ol))
    levels = sum(flags)
    if levels == 0:
        return None, None, None, None
    need = size * levels + gap * (levels - 1)
    if bottom - need < top_limit:
        # 空间不足：整体下移，保证全部可见且顺序不变
        bottom = top_limit + need

    cur = bottom - size
    tops: list[float | None] = []
    for flag in flags:
        if flag:
            top = max(cur, top_limit)
            cur = top - size - gap
        else:
            top = None
        tops.append(top)
    return tuple(tops)  # (peak, jump, enclose, ol)


class SubWinWidget(QWidget):
    """绑定一个 business.SubWin 的绘图控件。"""

    def __init__(self, subwin, model, controller) -> None:
        super().__init__()
        self.subwin = subwin          # business.chart_model.SubWin
        self._model = model           # business.chart_model.ChartModel
        self._controller = controller  # ChartWin（负责管理悬浮窗与全局高亮）
        self.setMinimumHeight(MIN_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    # ------------------------------------------------------------------
    # 几何
    # ------------------------------------------------------------------
    def _top_margin(self) -> float:
        """顶部高度 = 标题行 + 图例行数 * 行高 + 留白（图例自动换行）。"""
        return TITLE_ROW_H + self._legend_rows() * LEGEND_ROW_H + LEGEND_PAD

    def _legend_items(self) -> list[tuple[str, str]]:
        if self.subwin is None:
            return []
        return [(s.color, s.column) for s in self.subwin.series]

    def _legend_item_width(self, fm, name: str) -> float:
        # 颜色方块(10) + 间隙(4) + 文本 + 右间距(12)
        return 14.0 + fm.horizontalAdvance(name) + 12.0

    def _legend_rows(self) -> int:
        """图例按当前宽度换行后的总行数。"""
        items = self._legend_items()
        if not items:
            return 0
        avail = max(1.0, self.width() - 20)
        fm = self.fontMetrics()
        rows = 1
        x = 10.0
        for _, name in items:
            sw = self._legend_item_width(fm, name)
            if x > 10 and x + sw > avail:
                x = 10.0
                rows += 1
            x += sw
        return rows

    def _plot_rect(self) -> QRectF:
        w = self.width()
        h = self.height()
        top = self._top_margin()
        return QRectF(MARGIN_LEFT, top,
                      max(1.0, w - MARGIN_LEFT - MARGIN_RIGHT),
                      max(1.0, h - top - AXIS_BAND))

    def _col_width(self, plot: QRectF) -> float:
        return plot.width() / max(1, self._model.show_days)

    def _x_for_col(self, plot: QRectF, col: int) -> float:
        return plot.left() + (col + 0.5) * self._col_width(plot)

    def _col_at(self, plot: QRectF, x: float) -> int:
        col = int((x - plot.left()) / self._col_width(plot))
        return max(0, min(col, self._model.show_days - 1))

    def _day_at(self, plot: QRectF, x: float) -> int:
        return self._model.offset + self._col_at(plot, x)

    # ------------------------------------------------------------------
    # 事件：时间柱点击 -> 全局高亮 + 悬浮窗
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton and pos.y() >= self._top_margin() - 4:
            plot = self._plot_rect()
            day = self._day_at(plot, pos.x())
            # 所有 sub_win 高亮同一天，并显示悬浮窗
            self._controller.set_active_day(day, self, event.globalPosition().toPoint())
        else:
            # 其他动作（右键等）关闭悬浮窗
            self._controller.clear_active_day()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        # 指针移出原时间柱（或移动到其他时间柱）-> 其他动作，关闭悬浮窗
        if self._controller.active_day is not None:
            plot = self._plot_rect()
            if plot.contains(event.position()):
                day = self._day_at(plot, event.position().x())
                if day != self._controller.active_day:
                    self._controller.clear_active_day()
            else:
                self._controller.clear_active_day()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._controller.clear_active_day()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        # 滚动属于其他动作，关闭悬浮窗
        self._controller.clear_active_day()
        super().wheelEvent(event)

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), COLOR_BG)

        model = self._model
        show = model.show_days
        if self.subwin is None or show <= 0 or model.total_days <= 0:
            painter.setPen(COLOR_TEXT)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "（暂无数据，请使用“编辑 → 添加数据”加载列项）")
            painter.end()
            return

        dense = show > DENSE_THRESHOLD
        if not dense:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        offset = model.offset
        plot = self._plot_rect()
        dates = model.data_store.get_dates()

        right_series = self.subwin.series_of_side("right")
        ohlc = self._ohlc()
        if ohlc is not None:
            # K 线窗口：用最高 / 最低价序列计算纵轴范围（不画折线）
            _, high, low, _ = ohlc
            left_series = [Series(HIGH_COLUMN, "left", "#e6194b", high),
                           Series(LOW_COLUMN, "left", "#3cb44b", low)]
        else:
            left_series = self.subwin.series_of_side("left")

        self._draw_title_legend(painter, plot)
        self._draw_vgrid(painter, plot, show, dense)
        self._draw_hgrid(painter, plot, left_series, right_series, offset, show)
        self._draw_highlight(painter, plot, offset, show)
        if ohlc is not None:
            self._draw_candles(painter, plot, offset, show, ohlc, dense)
            self._draw_trade_marks(painter, plot, offset, show, ohlc)
        else:
            self._draw_series_lines(painter, plot, left_series, right_series,
                                    offset, show, dense)
        self._draw_peak_labels(painter, plot, offset, show)
        self._draw_axis_ticks(painter, plot, left_series, right_series, offset, show)
        self._draw_date_axis(painter, plot, dates, offset, show)
        self._draw_border(painter, plot)
        painter.end()

    # ------------------------------------------------------------------
    # 纵轴范围（柱状窗口强制包含 0 基线）
    # ------------------------------------------------------------------
    def _range(self, series_list, offset: int, show: int):
        vmin, vmax = series_range(series_list, offset, show)
        if vmin is None:
            return None, None
        if self.subwin is not None and getattr(self.subwin, "kind", "line") == "bar":
            vmin = min(vmin, 0.0)
            vmax = max(vmax, 0.0)
        return vmin, vmax

    def _ohlc(self):
        """K 线窗口的 (open, high, low, close)；非 K 线窗口或无开高低收列时返回 None。"""
        if self.subwin is None or getattr(self.subwin, "kind", "line") != "candle":
            return None
        return self._model.data_store.get_ohlc()

    def _price_range(self, ohlc, offset: int, show: int):
        """K 线纵轴范围：可见窗口内最低价 ~ 最高价，留 5% 边距。"""
        _, high, low, _ = ohlc
        vmin = vmax = None
        for arr in (high, low):
            seg = np.asarray(arr[offset:offset + show], dtype=float)
            seg = seg[np.isfinite(seg)]
            if seg.size == 0:
                continue
            lo, hi = float(seg.min()), float(seg.max())
            vmin = lo if vmin is None else min(vmin, lo)
            vmax = hi if vmax is None else max(vmax, hi)
        if vmin is None:
            return None, None
        pad = (vmax - vmin) * 0.05 or (abs(vmax) * 0.02 or 0.01)
        return vmin - pad, vmax + pad

    # ------------------------------------------------------------------
    # K 线 + 交易标记（模拟盘记录文件）
    # ------------------------------------------------------------------
    def _draw_candles(self, painter: QPainter, plot: QRectF, offset: int,
                      show: int, ohlc, dense: bool) -> None:
        open_, high, low, close = ohlc
        vmin, vmax = self._price_range(ohlc, offset, show)
        if vmin is None or vmax <= vmin:
            return
        col_w = self._col_width(plot)
        body_w = max(1.0, min(col_w * 0.62, 14.0))
        up_color = QColor("#e6194b")    # 阳线（收 >= 开）红
        down_color = QColor("#3cb44b")  # 阴线（收 < 开）绿
        for i in range(show):
            idx = offset + i
            if idx < 0 or idx >= len(close):
                continue
            o, h, l, c = open_[idx], high[idx], low[idx], close[idx]
            if not (np.isfinite(o) and np.isfinite(h)
                    and np.isfinite(l) and np.isfinite(c)):
                continue
            x = plot.left() + (i + 0.5) * col_w
            y = lambda v: plot.bottom() - (v - vmin) / (vmax - vmin) * plot.height()  # noqa: E731
            color = up_color if c >= o else down_color
            pen = QPen(color, 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawLine(QPointF(x, y(h)), QPointF(x, y(l)))
            top, bottom = (y(c), y(o)) if c >= o else (y(o), y(c))
            painter.fillRect(QRectF(x - body_w / 2.0, top, body_w,
                                    max(1.0, bottom - top)), color)

    def _draw_trade_marks(self, painter: QPainter, plot: QRectF, offset: int,
                          show: int, ohlc) -> None:
        """在最低价下方画 B（红，向上），在最高价上方画 S（绿，向下）。"""
        marks = self._model.data_store.get_trade_marks()
        if len(marks) == 0:
            return
        _, high, low, close = ohlc
        vmin, vmax = self._price_range(ohlc, offset, show)
        if vmin is None or vmax <= vmin:
            return
        col_w = self._col_width(plot)
        size = 7.0
        for i in range(show):
            idx = offset + i
            if idx < 0 or idx >= len(marks) or idx >= len(close):
                continue
            mark = str(marks[idx]).strip().upper()
            if not mark:
                continue
            x = plot.left() + (i + 0.5) * col_w
            if "B" in mark:
                base = low[idx] if np.isfinite(low[idx]) else close[idx]
                y = plot.bottom() - (base - vmin) / (vmax - vmin) * plot.height() + size
                self._draw_arrow(painter, x, y, size, True, QColor("#ff3b30"))
            if "S" in mark:
                base = high[idx] if np.isfinite(high[idx]) else close[idx]
                y = plot.bottom() - (base - vmin) / (vmax - vmin) * plot.height() - size
                self._draw_arrow(painter, x, y, size, False, QColor("#00b050"))

    def _draw_arrow(self, painter: QPainter, x: float, y: float, size: float,
                    up: bool, color: QColor) -> None:
        path = QPainterPath()
        if up:
            path.moveTo(x, y - size)
            path.lineTo(x - size * 0.62, y + size * 0.45)
            path.lineTo(x + size * 0.62, y + size * 0.45)
        else:
            path.moveTo(x, y + size)
            path.lineTo(x - size * 0.62, y - size * 0.45)
            path.lineTo(x + size * 0.62, y - size * 0.45)
        path.closeSubpath()
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPath(path)
        painter.restore()

    def _draw_title_legend(self, painter: QPainter, plot: QRectF) -> None:
        # 标题行（左上角）
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(COLOR_TEXT)
        title_rect = QRectF(10, 2, max(10.0, self.width() - 20), TITLE_ROW_H)
        name = self.subwin.name if self.subwin.name else "未命名"
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignLeft
                         | Qt.AlignmentFlag.AlignVCenter,
                         painter.fontMetrics().elidedText(
                             name, Qt.TextElideMode.ElideRight,
                             int(title_rect.width())))
        font.setBold(False)
        painter.setFont(font)

        # 图例行：颜色方块 + 列项名，从左往右，一行放不下自动换行，保证每个序列完整显示
        items = self._legend_items()
        if not items:
            return
        avail = max(1.0, self.width() - 20)
        x = 10.0
        y = TITLE_ROW_H + 2.0
        for color, col_name in items:
            fm = painter.fontMetrics()
            sw = self._legend_item_width(fm, col_name)
            if x > 10 and x + sw > avail:
                x = 10.0
                y += LEGEND_ROW_H
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRect(QRectF(x, y + 3, 10, 10))
            painter.setPen(COLOR_TEXT)
            painter.drawText(QRectF(x + 14, y - 2,
                                    fm.horizontalAdvance(col_name) + 4, LEGEND_ROW_H),
                             Qt.AlignmentFlag.AlignLeft
                             | Qt.AlignmentFlag.AlignVCenter, col_name)
            x += sw

    def _draw_vgrid(self, painter: QPainter, plot: QRectF, show: int, dense: bool) -> None:
        if dense:
            step = max(1, show // 50)
        else:
            step = 1
        pen = QPen(COLOR_GRID, 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        col_w = self._col_width(plot)
        for col in range(0, show, step):
            x = plot.left() + col * col_w
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

    def _draw_hgrid(self, painter: QPainter, plot: QRectF,
                    left_series, right_series, offset: int, show: int) -> None:
        src = left_series or right_series
        vmin, vmax = self._range(src, offset, show)
        if vmin is None:
            return
        pen = QPen(COLOR_GRID, 1, Qt.PenStyle.DotLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        for v in calc_ticks(vmin, vmax):
            y = plot.bottom() - (v - vmin) / (vmax - vmin) * plot.height()
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

    def _draw_highlight(self, painter: QPainter, plot: QRectF,
                        offset: int, show: int) -> None:
        """高亮全局点击的时间柱（所有 sub_win 高亮同一天）。"""
        day = self._controller.active_day if self._controller is not None else None
        if day is None:
            return
        col = day - offset
        if col < 0 or col >= show:
            return
        col_w = self._col_width(plot)
        x = plot.left() + col * col_w
        painter.fillRect(QRectF(x, plot.top(), col_w, plot.height()),
                         QColor(255, 255, 255, 22))
        pen = QPen(QColor(255, 255, 255, 130), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        cx = x + col_w / 2.0
        painter.drawLine(QPointF(cx, plot.top()), QPointF(cx, plot.bottom()))

    def _draw_series_lines(self, painter: QPainter, plot: QRectF,
                           left_series, right_series, offset: int,
                           show: int, dense: bool) -> None:
        # 左纵列先画，右纵列后画（右纵列在上层）
        self._draw_side(painter, plot, left_series, offset, show, dense)
        self._draw_side(painter, plot, right_series, offset, show, dense)

    def _draw_peak_labels(self, painter: QPainter, plot: QRectF,
                          offset: int, show: int) -> None:
        """在“收盘价”上方绘制已勾选的标签。

        层级（自下而上）：
            收盘价 → 峰值标签（T 红 / B 绿） → 跳开标签（I 橙 / D 蓝）
            → 包围标签（R 紫 / G 青） → 一字板标签（Y 洋红）
        只有 sub_win.labels 中启用的标签才绘制（在“添加数据”中勾选）；
        同一交易日多种标签并存时按上述层级叠加，互不重叠。
        """
        close_series = next(
            (s for s in self.subwin.series if s.column == CLOSE_COLUMN), None)
        if close_series is None:
            return
        store = self._model.data_store
        # 标签为可选开关：只有在该 sub_win 中勾选的标签才绘制
        enabled = getattr(self.subwin, "labels", ())
        peaks = store.get_peak_labels()
        jumps = store.get_jump_labels()
        encloses = store.get_enclose_labels()
        ols = store.get_ol_labels()
        has_peak = (PEAK_LABEL_COLUMN in enabled
                    and peaks is not None and len(peaks) > 0)
        has_jump = (JUMP_LABEL_COLUMN in enabled
                    and jumps is not None and len(jumps) > 0)
        has_enclose = (ENCLOSE_LABEL_COLUMN in enabled
                       and encloses is not None and len(encloses) > 0)
        has_ol = (OL_LABEL_COLUMN in enabled
                  and ols is not None and len(ols) > 0)
        if not has_peak and not has_jump and not has_enclose and not has_ol:
            return
        vmin, vmax = series_range([close_series], offset, show)
        if vmin is None:
            return
        # 固定大小、不受缩放影响；始终绘制（时间柱过窄时也显示）
        size = PEAK_LABEL_SIZE
        gap = LABEL_STACK_GAP
        col_w = self._col_width(plot)
        values = close_series.values
        for i in range(show):
            idx = offset + i
            if idx < 0 or idx >= len(values):
                continue
            v = values[idx]
            if not np.isfinite(v):
                continue
            peak = str(peaks[idx]).strip() if has_peak and idx < len(peaks) else ""
            jump = str(jumps[idx]).strip() if has_jump and idx < len(jumps) else ""
            enclose = (str(encloses[idx]).strip()
                       if has_enclose and idx < len(encloses) else "")
            ol = str(ols[idx]).strip() if has_ol and idx < len(ols) else ""
            if peak not in PEAK_LABELS_DRAWN:
                peak = ""
            if jump not in JUMP_LABELS_DRAWN:
                jump = ""
            if enclose not in ENCLOSE_LABELS_DRAWN:
                enclose = ""
            if ol not in OL_LABELS_DRAWN:
                ol = ""
            if not peak and not jump and not enclose and not ol:
                continue
            x = plot.left() + (i + 0.5) * col_w
            y = plot.bottom() - (float(v) - vmin) / (vmax - vmin) * plot.height()
            bottom = y - 3.0  # 标签列底边，紧贴收盘价上方
            peak_top, jump_top, enclose_top, ol_top = label_stack_tops(
                bottom, plot.top(), size, bool(peak), bool(jump),
                bool(enclose), bool(ol), gap)

            if peak:
                self._draw_label_marker(painter, x, peak_top, size, peak,
                                        PEAK_LABEL_COLORS[peak])
            if jump:
                self._draw_label_marker(painter, x, jump_top, size, jump,
                                        JUMP_LABEL_COLORS[jump])
            if enclose:
                self._draw_label_marker(painter, x, enclose_top, size, enclose,
                                        ENCLOSE_LABEL_COLORS[enclose])
            if ol:
                self._draw_label_marker(painter, x, ol_top, size, ol,
                                        OL_LABEL_COLORS[ol])

    def _draw_label_marker(self, painter: QPainter, x: float, top: float,
                           size: float, lab: str, color: QColor) -> None:
        """绘制单个标签：彩色正方形 + 中间白色镂空字母。"""
        rect = QRectF(x - size / 2.0, top, size, size)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRect(rect)
        painter.setPen(QColor("#ffffff"))
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(max(7, int(size * 0.58)))
        painter.setFont(font)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, lab)
        painter.restore()

    def _draw_side(self, painter: QPainter, plot: QRectF, series_list,
                   offset: int, show: int, dense: bool) -> None:
        if not series_list:
            return
        vmin, vmax = self._range(series_list, offset, show)
        if vmin is None:
            return
        is_bar = self.subwin is not None and getattr(self.subwin, "kind", "line") == "bar"
        col_w = self._col_width(plot)
        for s in series_list:
            arr = s.values
            if len(arr) == 0:
                continue
            # 柱状窗口：左侧持仓股数画柱状图（0 基线），其余仍画折线
            if is_bar and s.column == HOLDING_COLUMN:
                self._draw_bars(painter, plot, s, vmin, vmax, offset, show, col_w)
                continue
            color = QColor(s.color)
            path = QPainterPath()
            started = False
            for i in range(show):
                idx = offset + i
                if idx < 0 or idx >= len(arr):
                    started = False
                    continue
                v = arr[idx]
                if not np.isfinite(v):
                    started = False
                    continue
                x = plot.left() + (i + 0.5) * col_w
                y = plot.bottom() - (float(v) - vmin) / (vmax - vmin) * plot.height()
                if not started:
                    path.moveTo(x, y)
                    started = True
                else:
                    path.lineTo(x, y)
            pen = QPen(color, 1.6)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            # 数据点（密集时跳过，保证性能）
            if not dense:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                r = 2.2
                for i in range(show):
                    idx = offset + i
                    if idx < 0 or idx >= len(arr):
                        continue
                    v = arr[idx]
                    if not np.isfinite(v):
                        continue
                    x = plot.left() + (i + 0.5) * col_w
                    y = plot.bottom() - (float(v) - vmin) / (vmax - vmin) * plot.height()
                    painter.drawEllipse(QPointF(x, y), r, r)

    def _draw_axis_ticks(self, painter: QPainter, plot: QRectF,
                         left_series, right_series, offset: int, show: int) -> None:
        # 左纵列刻度
        self._draw_tick_side(painter, plot, left_series, offset, show,
                             side="left")
        # 右纵列刻度
        self._draw_tick_side(painter, plot, right_series, offset, show,
                             side="right")

    def _draw_bars(self, painter: QPainter, plot: QRectF, s, vmin: float,
                   vmax: float, offset: int, show: int, col_w: float) -> None:
        """柱状图（从 0 基线向上 / 向下）。"""
        arr = s.values
        base = 0.0 if vmin <= 0.0 <= vmax else vmin
        y_base = plot.bottom() - (base - vmin) / (vmax - vmin) * plot.height()
        bar_w = max(1.0, col_w * 0.55)
        color = QColor(s.color)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for i in range(show):
            idx = offset + i
            if idx < 0 or idx >= len(arr):
                continue
            v = arr[idx]
            if not np.isfinite(v) or v == 0:
                continue
            x = plot.left() + (i + 0.5) * col_w
            y = plot.bottom() - (float(v) - vmin) / (vmax - vmin) * plot.height()
            painter.drawRect(QRectF(x - bar_w / 2.0, min(y, y_base),
                                    bar_w, abs(y_base - y)))
        painter.restore()

    def _draw_tick_side(self, painter: QPainter, plot: QRectF, series_list,
                        offset: int, show: int, side: str) -> None:
        vmin, vmax = self._range(series_list, offset, show)
        if vmin is None:
            return
        ticks = calc_ticks(vmin, vmax)
        step = (vmax - vmin) / (len(ticks) - 1) if len(ticks) > 1 else 0.0
        tick_pen = QPen(COLOR_AXIS, 1)
        tick_pen.setCosmetic(True)
        for v in ticks:
            y = plot.bottom() - (v - vmin) / (vmax - vmin) * plot.height()
            painter.setPen(tick_pen)
            if side == "left":
                painter.drawLine(QPointF(plot.left(), y), QPointF(plot.left() - 6, y))
                rect = QRectF(0, y - 9, MARGIN_LEFT - 10, 18)
                flags = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            else:
                painter.drawLine(QPointF(plot.right(), y), QPointF(plot.right() + 6, y))
                rect = QRectF(plot.right() + 8, y - 9, MARGIN_RIGHT - 12, 18)
                flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            painter.setPen(COLOR_TEXT)
            painter.drawText(rect, flags, format_tick(v, step))

    def _draw_date_axis(self, painter: QPainter, plot: QRectF,
                        dates, offset: int, show: int) -> None:
        # 底部时间轴分界线
        line_pen = QPen(COLOR_AXIS, 1)
        line_pen.setCosmetic(True)
        painter.setPen(line_pen)
        painter.drawLine(QPointF(plot.left(), plot.bottom()),
                         QPointF(plot.right(), plot.bottom()))

        label_step = max(1, show // 6)
        painter.setPen(COLOR_TEXT)
        col_w = self._col_width(plot)
        band_rect = QRectF(plot.left(), plot.bottom(),
                           plot.width(), AXIS_BAND)

        for col in range(0, show, label_step):
            idx = offset + col
            if idx < 0 or idx >= len(dates):
                continue
            x = plot.left() + (col + 0.5) * col_w
            rect = QRectF(x - col_w / 2, band_rect.top(), col_w, AXIS_BAND)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter,
                             short_date(str(dates[idx])))
        # 最后一个时间柱也标记
        last_col = show - 1
        idx = offset + last_col
        if 0 <= idx < len(dates):
            x = plot.left() + (last_col + 0.5) * col_w
            rect = QRectF(x - col_w / 2, band_rect.top(), col_w, AXIS_BAND)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter,
                             short_date(str(dates[idx])))

    def _draw_border(self, painter: QPainter, plot: QRectF) -> None:
        pen = QPen(COLOR_AXIS, 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(plot)
