package org.anyisp.viewfinder

import android.content.Context
import android.os.Build
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

data class CcmAnchor(
    val cctK: Double,
    val duv: Double,
    val matRowMajor: FloatArray, // 9 floats [m00, m01, m02, m10, m11, m12, m20, m21, m22]
)

data class LoadedDeviceProfile(
    val deviceId: String,
    val cameraId: String,
    val cfaPattern: String,
    val whiteLevel: Float,
    val blackLevelRggb: FloatArray,
    val lscRows: Int,
    val lscCols: Int,
    val lscRgba8: ByteArray?,
    val neutralWbRef: FloatArray?,
    val ccms: List<CcmAnchor>,
    val sourceLabel: String,
) {
    /**
     * Interpolates a white-point-preserving 3x3 Camera_RGB_WB -> Linear sRGB CCM for (cctK, duv),
     * returned in OpenGL column-major order [m00, m10, m20, m01, m11, m21, m02, m12, m22].
     */
    fun interpolateCcmColMajor(cctK: Double, duv: Double): FloatArray {
        val rowMajor = when {
            ccms.isEmpty() -> CANONICAL_CCM_ROW_MAJOR.copyOf()
            ccms.size == 1 -> normalizeRows(ccms[0].matRowMajor)
            ccms.size == 2 -> {
                val sorted = ccms.sortedBy { 1e6 / max(it.cctK, 1000.0) }
                val ma = 1e6 / max(sorted[0].cctK, 1000.0)
                val mb = 1e6 / max(sorted[1].cctK, 1000.0)
                val target = 1e6 / max(cctK, 1000.0)
                val t = if (abs(mb - ma) < 1e-3) 0.5 else ((target - ma) / (mb - ma)).coerceIn(0.0, 1.0)
                val out = FloatArray(9) { i ->
                    ((1.0 - t) * sorted[0].matRowMajor[i] + t * sorted[1].matRowMajor[i]).toFloat()
                }
                normalizeRows(out)
            }
            else -> {
                val targetM = 1e6 / max(cctK, 1000.0)
                val w = DoubleArray(ccms.size)
                var wSum = 0.0
                for (i in ccms.indices) {
                    val dm = (targetM - 1e6 / max(ccms[i].cctK, 1000.0)) / 100.0
                    val dd = (duv - ccms[i].duv) / 0.01
                    val d2 = dm * dm + dd * dd
                    if (d2 < 1e-8) return rowMajorToColMajor(normalizeRows(ccms[i].matRowMajor))
                    w[i] = 1.0 / d2
                    wSum += w[i]
                }
                val out = FloatArray(9)
                for (k in 0 until 9) {
                    var acc = 0.0
                    for (i in ccms.indices) acc += (w[i] / wSum) * ccms[i].matRowMajor[k]
                    out[k] = acc.toFloat()
                }
                normalizeRows(out)
            }
        }
        return rowMajorToColMajor(rowMajor)
    }

    companion object {
        val CANONICAL_CCM_ROW_MAJOR = floatArrayOf(
            1.62f, -0.52f, -0.10f,
            -0.22f, 1.44f, -0.22f,
            0.04f, -0.42f, 1.38f,
        )

        val CANONICAL_CCM_COL_MAJOR = rowMajorToColMajor(CANONICAL_CCM_ROW_MAJOR)

        fun normalizeRows(rm: FloatArray): FloatArray {
            val out = FloatArray(9)
            for (r in 0 until 3) {
                val s = rm[r * 3] + rm[r * 3 + 1] + rm[r * 3 + 2]
                val inv = if (abs(s) < 1e-5f) 1f else 1f / s
                out[r * 3] = rm[r * 3] * inv
                out[r * 3 + 1] = rm[r * 3 + 1] * inv
                out[r * 3 + 2] = rm[r * 3 + 2] * inv
            }
            return out
        }

        fun rowMajorToColMajor(rm: FloatArray): FloatArray = floatArrayOf(
            rm[0], rm[3], rm[6],
            rm[1], rm[4], rm[7],
            rm[2], rm[5], rm[8],
        )
    }
}

object DeviceProfileLoader {
    private const val TAG = "DeviceProfileLoader"

    fun readSystemProperty(key: String): String? {
        try {
            val cls = Class.forName("android.os.SystemProperties")
            val method = cls.getMethod("get", String::class.java, String::class.java)
            val v = (method.invoke(null, key, "") as? String)?.trim()
            if (!v.isNullOrEmpty()) return v
        } catch (_: Throwable) {
        }
        try {
            val proc = ProcessBuilder("/system/bin/getprop", key).redirectErrorStream(true).start()
            val out = proc.inputStream.bufferedReader().use { it.readText() }.trim()
            proc.waitFor()
            if (out.isNotEmpty()) return out
        } catch (_: Throwable) {
        }
        return null
    }

    private fun currentHardwareTokens(): Set<String> {
        val raw = listOfNotNull(
            readSystemProperty("ro.product.vendor.device"),
            readSystemProperty("ro.product.vendor.model"),
            readSystemProperty("ro.product.odm.device"),
            readSystemProperty("ro.product.odm.model"),
            readSystemProperty("ro.board.platform"),
            readSystemProperty("ro.soc.model"),
            Build.DEVICE,
            Build.MODEL,
            Build.HARDWARE,
            Build.BOARD,
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else null,
        )
        return raw.map { it.lowercase(Locale.US).trim() }
            .filter { it.isNotEmpty() && it != "unknown" && !it.contains("trebledroid") && !it.contains("tdgsi") && it != "qcom" }
            .toSet()
    }

    fun loadForCamera(context: Context, cameraId: String): LoadedDeviceProfile? {
        val hwTokens = currentHardwareTokens()
        Log.i(TAG, "Hardware match tokens for cam $cameraId: $hwTokens")

        // 1. Check user-pushed profiles in external storage first
        val extDir = context.getExternalFilesDir("profiles")
        if (extDir != null && extDir.isDirectory) {
            extDir.listFiles { f -> f.extension.equals("json", ignoreCase = true) }?.forEach { file ->
                try {
                    val obj = JSONObject(file.readText())
                    if (matchesDevice(obj, cameraId, hwTokens)) {
                        return parseProfile(obj, "User (${file.name})")
                    }
                } catch (e: Throwable) {
                    Log.w(TAG, "Failed parsing user profile ${file.name}", e)
                }
            }
        }

        // 2. Check bundled assets/profiles/
        val assetNames = context.assets.list("profiles") ?: emptyArray()
        for (name in assetNames) {
            if (!name.endsWith(".json")) continue
            try {
                val txt = context.assets.open("profiles/$name").bufferedReader().use { it.readText() }
                val obj = JSONObject(txt)
                if (matchesDevice(obj, cameraId, hwTokens)) {
                    return parseProfile(obj, "Bundled (${name.removeSuffix(".json")})")
                }
            } catch (e: Throwable) {
                Log.w(TAG, "Failed parsing bundled profile $name", e)
            }
        }
        return null
    }

    private fun matchesDevice(obj: JSONObject, cameraId: String, hwTokens: Set<String>): Boolean {
        val profCam = obj.optString("camera_id", "0")
        if (profCam != cameraId) return false

        val mk = obj.optJSONObject("match_keys") ?: return false
        val candidates = listOf(
            mk.optString("resolved_device", ""),
            mk.optString("resolved_model", ""),
            mk.optString("soc_model", ""),
            mk.optString("board", ""),
        ).map { it.lowercase(Locale.US).trim() }
            .filter { it.isNotEmpty() && it != "unknown" && !it.contains("trebledroid") && !it.contains("tdgsi") && it != "qcom" }

        return candidates.any { cand -> hwTokens.contains(cand) }
    }

    private fun parseProfile(obj: JSONObject, sourceLabel: String): LoadedDeviceProfile {
        val blArr = obj.optJSONArray("black_level_rggb")
        val bl = FloatArray(4) { i -> blArr?.optDouble(i, 0.0)?.toFloat() ?: 0f }

        var lscRows = 1
        var lscCols = 1
        var lscRgba8: ByteArray? = null
        val lscJson = obj.optJSONArray("lsc_grid_rggb")
        if (lscJson != null && lscJson.length() == 4) {
            val ch0 = lscJson.optJSONArray(0)
            if (ch0 != null && ch0.length() > 0) {
                lscRows = ch0.length()
                lscCols = ch0.optJSONArray(0)?.length() ?: 1
                val bytes = ByteArray(lscRows * lscCols * 4)
                for (r in 0 until lscRows) {
                    for (c in 0 until lscCols) {
                        val base = (r * lscCols + c) * 4
                        for (ch in 0 until 4) {
                            val g = lscJson.getJSONArray(ch).getJSONArray(r).getDouble(c).toFloat()
                            val enc = ((g / RawIspRenderer.LSC_MAX_ENCODING) * 255f).roundToInt().coerceIn(0, 255)
                            bytes[base + ch] = enc.toByte()
                        }
                    }
                }
                lscRgba8 = bytes
            }
        }

        val wbArr = obj.optJSONArray("neutral_wb_ref")
        val wbRef = if (wbArr != null && wbArr.length() == 3) {
            floatArrayOf(wbArr.getDouble(0).toFloat(), wbArr.getDouble(1).toFloat(), wbArr.getDouble(2).toFloat())
        } else {
            null
        }

        val ccms = mutableListOf<CcmAnchor>()
        val ccmsArr = obj.optJSONArray("ccms")
        if (ccmsArr != null) {
            for (i in 0 until ccmsArr.length()) {
                val cObj = ccmsArr.getJSONObject(i)
                val matArr = cObj.getJSONArray("matrix_cam_to_srgb")
                val rm = FloatArray(9)
                for (r in 0 until 3) {
                    val row = matArr.getJSONArray(r)
                    for (c in 0 until 3) {
                        rm[r * 3 + c] = row.getDouble(c).toFloat()
                    }
                }
                ccms.add(
                    CcmAnchor(
                        cctK = cObj.optDouble("cct_k", 5500.0),
                        duv = cObj.optDouble("duv", 0.0),
                        matRowMajor = rm,
                    )
                )
            }
        }

        return LoadedDeviceProfile(
            deviceId = obj.optString("device_id", "unknown"),
            cameraId = obj.optString("camera_id", "0"),
            cfaPattern = obj.optString("cfa_pattern", "RGGB").uppercase(Locale.US),
            whiteLevel = obj.optDouble("white_level", 1023.0).toFloat(),
            blackLevelRggb = bl,
            lscRows = lscRows,
            lscCols = lscCols,
            lscRgba8 = lscRgba8,
            neutralWbRef = wbRef,
            ccms = ccms,
            sourceLabel = sourceLabel,
        )
    }
}
