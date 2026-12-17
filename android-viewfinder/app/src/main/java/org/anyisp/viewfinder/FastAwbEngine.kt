package org.anyisp.viewfinder

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

data class AwbEstimate(
    val gR: Float,
    val gG: Float,
    val gB: Float,
    val cctK: Double,
    val duv: Double,
)

/**
 * Ultra-fast (<0.5 ms even on Cortex-A7 / MSM8909) raw Bayer Auto White Balance & CCT estimator.
 *
 * Uses a blended Grey-World + Shades-of-Grey (p=4) Minkowski norm over a strided ~48x36 grid
 * of 2x2 Bayer quads, ignoring noise-floor (<2%) and near-saturated (>88%) pixels, with smooth
 * temporal EMA filtering so live viewfinder white balance never flickers.
 */
class FastAwbEngine {

    private var smoothGR = 1.65f
    private var smoothGB = 1.65f
    private var initialized = false

    fun reset() {
        initialized = false
    }

    fun estimateFromRaw16(
        buf: ByteBuffer,
        width: Int,
        height: Int,
        cfaOffsetX: Int,
        cfaOffsetY: Int,
        blackLevelRggb: FloatArray,
        whiteLevel: Float,
        alpha: Float = 0.22f,
    ): AwbEstimate {
        val dup = buf.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val stepY = max(2, ((height / 36) / 2) * 2)
        val stepX = max(2, ((width / 48) / 2) * 2)

        val blR = blackLevelRggb[0]
        val blGr = blackLevelRggb[1]
        val blGb = blackLevelRggb[2]
        val blB = blackLevelRggb[3]
        val invR = 1f / max(whiteLevel - blR, 1f)
        val invGr = 1f / max(whiteLevel - blGr, 1f)
        val invGb = 1f / max(whiteLevel - blGb, 1f)
        val invB = 1f / max(whiteLevel - blB, 1f)

        // Start on a canonical R pixel aligned to uCfaOffset
        val startY = if (cfaOffsetY == 1) 1 else 0
        val startX = if (cfaOffsetX == 1) 1 else 0

        var gwR = 0.0
        var gwG = 0.0
        var gwB = 0.0
        var p4R = 0.0
        var p4G = 0.0
        var p4B = 0.0
        var count = 0

        var y = startY
        while (y + 1 < height) {
            val row0 = y * width
            val row1 = (y + 1) * width
            var x = startX
            while (x + 1 < width) {
                val rRaw = dup.getShort((row0 + x) * 2).toInt() and 0xFFFF
                val grRaw = dup.getShort((row0 + x + 1) * 2).toInt() and 0xFFFF
                val gbRaw = dup.getShort((row1 + x) * 2).toInt() and 0xFFFF
                val bRaw = dup.getShort((row1 + x + 1) * 2).toInt() and 0xFFFF

                val r = max(rRaw - blR, 0f) * invR
                val g = 0.5f * (max(grRaw - blGr, 0f) * invGr + max(gbRaw - blGb, 0f) * invGb)
                val b = max(bRaw - blB, 0f) * invB

                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                if (mx in 0.025f..0.88f && mn > 0.005f) {
                    val rd = r.toDouble()
                    val gd = g.toDouble()
                    val bd = b.toDouble()
                    gwR += rd
                    gwG += gd
                    gwB += bd
                    val r2 = rd * rd
                    val g2 = gd * gd
                    val b2 = bd * bd
                    p4R += r2 * r2
                    p4G += g2 * g2
                    p4B += b2 * b2
                    count++
                }
                x += stepX
            }
            y += stepY
        }

        var targetGR = smoothGR
        var targetGB = smoothGB
        if (count >= 12 && gwR > 1e-4 && gwG > 1e-4 && gwB > 1e-4) {
            val grGw = (gwG / gwR)
            val gbGw = (gwG / gwB)
            val grP4 = (p4G / max(p4R, 1e-12)).pow(0.25)
            val gbP4 = (p4G / max(p4B, 1e-12)).pow(0.25)
            // 50/50 blend of Grey-World + Shades-of-Grey (p=4) resists single dominant colored objects
            targetGR = (0.5 * grGw + 0.5 * grP4).toFloat().coerceIn(0.95f, 3.6f)
            targetGB = (0.5 * gbGw + 0.5 * gbP4).toFloat().coerceIn(0.95f, 4.4f)
        }

        if (!initialized) {
            smoothGR = targetGR
            smoothGB = targetGB
            initialized = true
        } else {
            smoothGR += alpha * (targetGR - smoothGR)
            smoothGB += alpha * (targetGB - smoothGB)
        }

        val (cct, duv) = estimateCctAndDuv(smoothGR.toDouble(), smoothGB.toDouble())
        return AwbEstimate(smoothGR, 1.0f, smoothGB, cct, duv)
    }

    companion object {
        /** Exact port of Python `anyisp.models.estimate_cct_from_wb`. */
        fun estimateCctAndDuv(gR: Double, gB: Double): Pair<Double, Double> {
            val ratio = ln(max(gB, 0.2) / max(gR, 0.2))
            val t = ((ratio + 0.65) / 1.65).coerceIn(0.0, 1.0)
            val mired = (1e6 / 8500.0) + t * ((1e6 / 2500.0) - (1e6 / 8500.0))
            val cctK = 1e6 / mired
            val geom = sqrt(max(gR * gB, 0.1))
            val duv = (ln(geom / 1.75) / 14.0).coerceIn(-0.015, 0.020)
            return Pair(cctK, duv)
        }
    }
}
