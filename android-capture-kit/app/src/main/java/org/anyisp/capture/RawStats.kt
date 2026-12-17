package org.anyisp.capture

import android.graphics.Rect
import android.media.Image
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteOrder

data class RawSummaryStats(
    val width: Int,
    val height: Int,
    val rowStrideBytes: Int,
    val pixelStrideBytes: Int,
    val whiteLevel: Int,
    val minVal: Int,
    val maxVal: Int,
    val meanVal: Double,
    val p01: Int,
    val p50: Int,
    val p99: Int,
    val clippedCount: Long,
    val clippedFraction: Double,
    val channelMeans2x2: DoubleArray,
    val roiChannelMeans2x2: DoubleArray?,
    val roiPixelCount: Long,
) {
    fun toJson(): JSONObject {
        val obj = JSONObject()
        obj.put("width", width)
        obj.put("height", height)
        obj.put("row_stride_bytes", rowStrideBytes)
        obj.put("pixel_stride_bytes", pixelStrideBytes)
        obj.put("white_level_used", whiteLevel)
        obj.put("min", minVal)
        obj.put("max", maxVal)
        obj.put("mean", meanVal)
        obj.put("p01", p01)
        obj.put("p50", p50)
        obj.put("p99", p99)
        obj.put("p99_fraction_of_white", if (whiteLevel > 0) p99.toDouble() / whiteLevel else 0.0)
        obj.put("clipped_count", clippedCount)
        obj.put("clipped_fraction", clippedFraction)
        obj.put("channel_means_2x2_c00_c01_c10_c11", JSONArray().apply {
            for (m in channelMeans2x2) put(m)
        })
        if (roiChannelMeans2x2 != null) {
            obj.put("roi_pixel_count", roiPixelCount)
            obj.put("roi_channel_means_2x2_c00_c01_c10_c11", JSONArray().apply {
                for (m in roiChannelMeans2x2) put(m)
            })
        }
        return obj
    }
}

object RawWriter {

    /**
     * Writes an Android ImageFormat.RAW_SENSOR image as tightly-packed little-endian uint16
     * (exact width * height * 2 bytes, stripping any DMA rowStride padding) and computes
     * histogram + per-Bayer-channel summary statistics in a single pass.
     *
     * Uses buffer.duplicate() so the original Image buffer position remains untouched for DngCreator.
     */
    fun writeRaw16AndAnalyze(
        image: Image,
        outFile: File,
        whiteLevel: Int,
        roiSensorPx: Rect? = null,
    ): RawSummaryStats {
        val width = image.width
        val height = image.height
        val plane = image.planes[0]
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val buf = plane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        buf.rewind()

        val rowBytesLen = width * 2
        val rowBytes = ByteArray(rowBytesLen)
        val hist = IntArray(65536)

        var minVal = 65535
        var maxVal = 0
        var sumTotal = 0L
        var clippedCount = 0L
        val clipThresh = if (whiteLevel > 0) (whiteLevel - 2).coerceAtLeast(1) else 65534

        val chSum = LongArray(4)
        val chCnt = LongArray(4)
        val roiChSum = LongArray(4)
        val roiChCnt = LongArray(4)
        var roiPxCount = 0L

        BufferedOutputStream(FileOutputStream(outFile), 256 * 1024).use { out ->
            for (y in 0 until height) {
                val rowOffset = y * rowStride
                buf.position(rowOffset)
                buf.get(rowBytes, 0, rowBytesLen)
                out.write(rowBytes, 0, rowBytesLen)

                val yBit = (y and 1) shl 1
                val inRoiY = roiSensorPx != null && y >= roiSensorPx.top && y < roiSensorPx.bottom

                var x = 0
                var bi = 0
                while (x < width) {
                    val lo = rowBytes[bi].toInt() and 0xFF
                    val hi = rowBytes[bi + 1].toInt() and 0xFF
                    val v = lo or (hi shl 8)

                    hist[v]++
                    if (v < minVal) minVal = v
                    if (v > maxVal) maxVal = v
                    sumTotal += v
                    if (v >= clipThresh) clippedCount++

                    val ch = yBit or (x and 1)
                    chSum[ch] += v.toLong()
                    chCnt[ch]++

                    if (inRoiY && x >= roiSensorPx!!.left && x < roiSensorPx.right) {
                        roiChSum[ch] += v.toLong()
                        roiChCnt[ch]++
                        roiPxCount++
                    }

                    x++
                    bi += 2
                }
            }
        }

        val totalPixels = width.toLong() * height.toLong()
        val p01Target = (totalPixels * 0.01).toLong()
        val p50Target = (totalPixels * 0.50).toLong()
        val p99Target = (totalPixels * 0.99).toLong()

        var acc = 0L
        var p01 = 0
        var p50 = 0
        var p99 = 0
        var got01 = false
        var got50 = false
        var got99 = false
        for (v in 0 until 65536) {
            acc += hist[v]
            if (!got01 && acc >= p01Target) {
                p01 = v
                got01 = true
            }
            if (!got50 && acc >= p50Target) {
                p50 = v
                got50 = true
            }
            if (!got99 && acc >= p99Target) {
                p99 = v
                got99 = true
                break
            }
        }

        val chMeans = DoubleArray(4) { i ->
            if (chCnt[i] > 0) chSum[i].toDouble() / chCnt[i] else 0.0
        }
        val roiChMeans = if (roiSensorPx != null && roiPxCount > 0) {
            DoubleArray(4) { i ->
                if (roiChCnt[i] > 0) roiChSum[i].toDouble() / roiChCnt[i] else 0.0
            }
        } else {
            null
        }

        return RawSummaryStats(
            width = width,
            height = height,
            rowStrideBytes = rowStride,
            pixelStrideBytes = pixelStride,
            whiteLevel = whiteLevel,
            minVal = minVal,
            maxVal = maxVal,
            meanVal = if (totalPixels > 0) sumTotal.toDouble() / totalPixels else 0.0,
            p01 = p01,
            p50 = p50,
            p99 = p99,
            clippedCount = clippedCount,
            clippedFraction = if (totalPixels > 0) clippedCount.toDouble() / totalPixels else 0.0,
            channelMeans2x2 = chMeans,
            roiChannelMeans2x2 = roiChMeans,
            roiPixelCount = roiPxCount,
        )
    }
}
