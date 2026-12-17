package org.anyisp.capture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.util.Size
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Interactive overlay shown on the "Gray / White Reference Area" checklist step.
 * Lets the user tap (centers a box) or drag (draws a custom rectangle) directly over
 * the preview image, then maps the normalized box back into exact raw sensor pixel coordinates.
 */
class RoiOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    var roiEnabled: Boolean = false
        set(value) {
            field = value
            visibility = if (value) VISIBLE else GONE
            invalidate()
        }

    // Normalized [0, 1] rectangle in displayed preview coordinates
    private val roiNorm = RectF(0.35f, 0.35f, 0.65f, 0.65f)
    private var dragStartX = 0f
    private var dragStartY = 0f
    private var isDragging = false

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00E5FF")
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#2600E5FF")
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00E5FF")
        textSize = 32f
        isFakeBoldText = true
        setShadowLayer(4f, 0f, 1f, Color.BLACK)
    }

    private val dimPaint = Paint().apply {
        color = Color.parseColor("#55000000")
        style = Paint.Style.FILL
    }

    fun resetDefaultRoi() {
        roiNorm.set(0.35f, 0.35f, 0.65f, 0.65f)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!roiEnabled || width <= 0 || height <= 0) return

        val left = roiNorm.left * width
        val top = roiNorm.top * height
        val right = roiNorm.right * width
        val bottom = roiNorm.bottom * height

        // Lightly dim outside the selected gray box so the target is crystal clear
        canvas.drawRect(0f, 0f, width.toFloat(), top, dimPaint)
        canvas.drawRect(0f, bottom, width.toFloat(), height.toFloat(), dimPaint)
        canvas.drawRect(0f, top, left, bottom, dimPaint)
        canvas.drawRect(right, top, width.toFloat(), bottom, dimPaint)

        canvas.drawRect(left, top, right, bottom, fillPaint)
        canvas.drawRect(left, top, right, bottom, strokePaint)

        // Center crosshair
        val cx = (left + right) * 0.5f
        val cy = (top + bottom) * 0.5f
        canvas.drawLine(cx - 16f, cy, cx + 16f, cy, strokePaint)
        canvas.drawLine(cx, cy - 16f, cx, cy + 16f, strokePaint)

        val label = "GRAY ROI (tap or drag)"
        val labelY = if (top > 48f) top - 12f else bottom + 38f
        canvas.drawText(label, max(12f, left), min(height - 16f, labelY), textPaint)
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!roiEnabled || width <= 0 || height <= 0) return false
        val nx = (event.x / width).coerceIn(0f, 1f)
        val ny = (event.y / height).coerceIn(0f, 1f)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                dragStartX = nx
                dragStartY = ny
                isDragging = false
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (abs(nx - dragStartX) > 0.03f || abs(ny - dragStartY) > 0.03f) {
                    isDragging = true
                    roiNorm.set(
                        min(dragStartX, nx),
                        min(dragStartY, ny),
                        max(dragStartX, nx),
                        max(dragStartY, ny),
                    )
                    enforceMinSize()
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                if (!isDragging) {
                    // Single tap: center a 22% x 22% box at tap point
                    val half = 0.11f
                    roiNorm.set(
                        (nx - half).coerceIn(0f, 1f - 2 * half),
                        (ny - half).coerceIn(0f, 1f - 2 * half),
                        (nx + half).coerceIn(2 * half, 1f),
                        (ny + half).coerceIn(2 * half, 1f),
                    )
                    invalidate()
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun enforceMinSize() {
        val minSpan = 0.06f
        if (roiNorm.width() < minSpan) {
            val c = roiNorm.centerX().coerceIn(minSpan / 2f, 1f - minSpan / 2f)
            roiNorm.left = c - minSpan / 2f
            roiNorm.right = c + minSpan / 2f
        }
        if (roiNorm.height() < minSpan) {
            val c = roiNorm.centerY().coerceIn(minSpan / 2f, 1f - minSpan / 2f)
            roiNorm.top = c - minSpan / 2f
            roiNorm.bottom = c + minSpan / 2f
        }
    }

    /**
     * Converts the displayed preview ROI back into RAW sensor coordinates.
     *
     * Forward display transform from sensor (sx, sy) to preview (px, py) with clockwise
     * rotation R = (sensorOrientation - displayRotationDeg + 360) % 360:
     *   R = 0:   px = sx,     py = sy
     *   R = 90:  px = 1 - sy, py = sx
     *   R = 180: px = 1 - sx, py = 1 - sy
     *   R = 270: px = sy,     py = 1 - sx
     * (Front camera preview is additionally mirrored horizontally: px' = 1 - px.)
     */
    fun buildRoiSpec(
        rawSize: Size,
        sensorOrientation: Int,
        displayRotationDeg: Int,
        lensFacing: String,
    ): RoiSpec {
        val pNorm = RectF(roiNorm)

        // Undo horizontal mirror for front camera preview
        val unmirrored = if (lensFacing == "FRONT") {
            RectF(1f - pNorm.right, pNorm.top, 1f - pNorm.left, pNorm.bottom)
        } else {
            RectF(pNorm)
        }

        val cwRot = if (lensFacing == "FRONT") {
            (sensorOrientation + displayRotationDeg) % 360
        } else {
            (sensorOrientation - displayRotationDeg + 360) % 360
        }

        val corners = listOf(
            Pair(unmirrored.left, unmirrored.top),
            Pair(unmirrored.right, unmirrored.top),
            Pair(unmirrored.right, unmirrored.bottom),
            Pair(unmirrored.left, unmirrored.bottom),
        ).map { (px, py) ->
            when (cwRot) {
                90 -> Pair(py, 1f - px)
                180 -> Pair(1f - px, 1f - py)
                270 -> Pair(1f - py, px)
                else -> Pair(px, py)
            }
        }

        val sx0 = corners.minOf { it.first }.coerceIn(0f, 1f)
        val sy0 = corners.minOf { it.second }.coerceIn(0f, 1f)
        val sx1 = corners.maxOf { it.first }.coerceIn(0f, 1f)
        val sy1 = corners.maxOf { it.second }.coerceIn(0f, 1f)
        val sNorm = RectF(sx0, sy0, sx1, sy1)

        // Snap pixel bounds to even 2x2 Bayer boundaries so every channel is balanced
        val leftPx = ((sx0 * rawSize.width).roundToInt() and 0xFFFFFFFE.toInt()).coerceIn(0, rawSize.width - 2)
        val topPx = ((sy0 * rawSize.height).roundToInt() and 0xFFFFFFFE.toInt()).coerceIn(0, rawSize.height - 2)
        val rightPx = (((sx1 * rawSize.width).roundToInt() + 1) and 0xFFFFFFFE.toInt()).coerceIn(leftPx + 2, rawSize.width)
        val bottomPx = (((sy1 * rawSize.height).roundToInt() + 1) and 0xFFFFFFFE.toInt()).coerceIn(topPx + 2, rawSize.height)

        return RoiSpec(
            previewNorm = pNorm,
            rawSensorNorm = sNorm,
            rawSensorPx = Rect(leftPx, topPx, rightPx, bottomPx),
            sensorOrientation = sensorOrientation,
            displayRotationDeg = displayRotationDeg,
            lensFacing = lensFacing,
        )
    }
}
