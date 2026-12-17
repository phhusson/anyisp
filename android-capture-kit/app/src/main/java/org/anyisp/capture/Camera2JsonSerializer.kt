package org.anyisp.capture

import android.graphics.ImageFormat
import android.graphics.Point
import android.graphics.PointF
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.params.BlackLevelPattern
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.Face
import android.hardware.camera2.params.LensShadingMap
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.StreamConfigurationMap
import android.hardware.camera2.params.TonemapCurve
import android.os.Build
import android.util.Pair
import android.util.Range
import android.util.Rational
import android.util.Size
import android.util.SizeF
import org.json.JSONArray
import org.json.JSONObject

object Camera2JsonSerializer {

    private val VENDOR_PROP_KEYS = listOf(
        "ro.product.vendor.manufacturer",
        "ro.product.vendor.brand",
        "ro.product.vendor.model",
        "ro.product.vendor.device",
        "ro.product.vendor.name",
        "ro.product.vendor.marketname",
        "ro.product.odm.manufacturer",
        "ro.product.odm.brand",
        "ro.product.odm.model",
        "ro.product.odm.device",
        "ro.product.odm.marketname",
        "ro.vendor.build.fingerprint",
        "ro.odm.build.fingerprint",
        "ro.board.platform",
        "ro.hardware.chipname",
        "ro.boot.hardware",
        "ro.boot.hardware.sku",
        "ro.soc.manufacturer",
        "ro.soc.model",
    )

    fun readSystemProperty(key: String): String? {
        // 1. Try SystemProperties reflection first (fast)
        try {
            val cls = Class.forName("android.os.SystemProperties")
            val method = cls.getMethod("get", String::class.java, String::class.java)
            val v = (method.invoke(null, key, "") as? String)?.trim()
            if (!v.isNullOrEmpty()) return v
        } catch (_: Throwable) {
        }
        // 2. Fallback to /system/bin/getprop (works even under strict hidden-API restrictions)
        try {
            val proc = ProcessBuilder("/system/bin/getprop", key)
                .redirectErrorStream(true)
                .start()
            val out = proc.inputStream.bufferedReader().use { it.readText() }.trim()
            proc.waitFor()
            if (out.isNotEmpty()) return out
        } catch (_: Throwable) {
        }
        return null
    }

    private fun isGenericGsiValue(v: String?): Boolean {
        if (v.isNullOrBlank()) return true
        val lower = v.lowercase(java.util.Locale.US)
        return lower == "unknown" ||
            lower.contains("trebledroid") ||
            lower.contains("tdgsi") ||
            lower.contains("gsi_") ||
            lower.startsWith("aosp") ||
            lower == "generic" ||
            lower == "mainline"
    }

    fun resolveDeviceIdentity(): Triple<String, String, String> {
        val vManuf = readSystemProperty("ro.product.vendor.manufacturer")
            ?: readSystemProperty("ro.product.odm.manufacturer")
            ?: readSystemProperty("ro.product.vendor.brand")
        val vModel = readSystemProperty("ro.product.vendor.model")
            ?: readSystemProperty("ro.product.odm.model")
            ?: readSystemProperty("ro.product.vendor.marketname")
        val vDevice = readSystemProperty("ro.product.vendor.device")
            ?: readSystemProperty("ro.product.odm.device")
            ?: readSystemProperty("ro.product.vendor.name")

        val manuf = when {
            !isGenericGsiValue(vManuf) -> vManuf!!
            !isGenericGsiValue(Build.MANUFACTURER) -> Build.MANUFACTURER
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !Build.SOC_MANUFACTURER.isNullOrBlank() -> Build.SOC_MANUFACTURER
            else -> Build.MANUFACTURER
        }
        val model = when {
            !isGenericGsiValue(vModel) -> vModel!!
            !isGenericGsiValue(Build.MODEL) -> Build.MODEL
            !Build.HARDWARE.isNullOrBlank() -> Build.HARDWARE
            else -> Build.MODEL
        }
        val device = when {
            !isGenericGsiValue(vDevice) -> vDevice!!
            !isGenericGsiValue(Build.DEVICE) -> Build.DEVICE
            !Build.BOARD.isNullOrBlank() -> Build.BOARD
            else -> Build.DEVICE
        }
        return Triple(manuf, model, device)
    }

    fun buildDeviceInfoJson(): JSONObject {
        val obj = JSONObject()
        val (resolvedManuf, resolvedModel, resolvedDevice) = resolveDeviceIdentity()
        obj.put("resolved_manufacturer", resolvedManuf)
        obj.put("resolved_model", resolvedModel)
        obj.put("resolved_device", resolvedDevice)

        obj.put("manufacturer", Build.MANUFACTURER)
        obj.put("brand", Build.BRAND)
        obj.put("model", Build.MODEL)
        obj.put("device", Build.DEVICE)
        obj.put("product", Build.PRODUCT)
        obj.put("hardware", Build.HARDWARE)
        obj.put("board", Build.BOARD)
        obj.put("fingerprint", Build.FINGERPRINT)
        obj.put("sdk_int", Build.VERSION.SDK_INT)
        obj.put("android_release", Build.VERSION.RELEASE)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            obj.put("soc_manufacturer", Build.SOC_MANUFACTURER)
            obj.put("soc_model", Build.SOC_MODEL)
        }

        val vendorProps = JSONObject()
        for (key in VENDOR_PROP_KEYS) {
            val v = readSystemProperty(key)
            if (v != null) vendorProps.put(key, v)
        }
        obj.put("vendor_props", vendorProps)
        return obj
    }

    fun cfaName(cfa: Int?): String = when (cfa) {
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB -> "RGGB"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> "GRBG"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> "GBRG"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> "BGGR"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGB -> "RGB"
        else -> "UNKNOWN($cfa)"
    }

    fun lensFacingName(facing: Int?): String = when (facing) {
        CameraCharacteristics.LENS_FACING_BACK -> "BACK"
        CameraCharacteristics.LENS_FACING_FRONT -> "FRONT"
        CameraCharacteristics.LENS_FACING_EXTERNAL -> "EXTERNAL"
        else -> "UNKNOWN($facing)"
    }

    fun hardwareLevelName(level: Int?): String = when (level) {
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
        else -> "UNKNOWN($level)"
    }

    fun serializeCharacteristics(cameraId: String, chars: CameraCharacteristics): JSONObject {
        val root = JSONObject()
        root.put("camera_id", cameraId)

        // Clean, strongly-typed parsed block for easy downstream consumption
        val parsed = JSONObject()
        val cfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        parsed.put("cfa_pattern", cfaName(cfa))
        parsed.put("cfa_code", cfa)
        parsed.put("lens_facing", lensFacingName(chars.get(CameraCharacteristics.LENS_FACING)))
        parsed.put("sensor_orientation", chars.get(CameraCharacteristics.SENSOR_ORIENTATION))
        parsed.put(
            "hardware_level",
            hardwareLevelName(chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL))
        )
        parsed.put("white_level", chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL))
        parsed.put(
            "black_level_pattern",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN))
        )
        parsed.put(
            "active_array_size",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE))
        )
        parsed.put(
            "pixel_array_size",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE))
        )
        parsed.put(
            "pre_correction_active_array_size",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE))
        )
        parsed.put(
            "physical_size_mm",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE))
        )
        parsed.put(
            "sensitivity_range",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE))
        )
        parsed.put(
            "max_analog_sensitivity",
            chars.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY)
        )
        parsed.put(
            "exposure_time_range_ns",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE))
        )
        parsed.put(
            "reference_illuminant_1",
            chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1)
        )
        parsed.put(
            "reference_illuminant_2",
            chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)
        )
        parsed.put(
            "color_transform_1",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1))
        )
        parsed.put(
            "color_transform_2",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2))
        )
        parsed.put(
            "calibration_transform_1",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1))
        )
        parsed.put(
            "calibration_transform_2",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2))
        )
        parsed.put(
            "forward_matrix_1",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1))
        )
        parsed.put(
            "forward_matrix_2",
            serializeValue(chars.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2))
        )
        parsed.put(
            "focal_lengths",
            serializeValue(chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS))
        )
        parsed.put(
            "apertures",
            serializeValue(chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES))
        )
        parsed.put(
            "ae_available_modes",
            serializeValue(chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES))
        )
        parsed.put(
            "ae_compensation_range",
            serializeValue(chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE))
        )
        parsed.put(
            "ae_compensation_step",
            serializeValue(chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP))
        )
        parsed.put(
            "available_capabilities",
            serializeValue(chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES))
        )
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (map != null) {
            parsed.put("raw_sensor_sizes", serializeValue(map.getOutputSizes(ImageFormat.RAW_SENSOR)))
            parsed.put("jpeg_sizes", serializeValue(map.getOutputSizes(ImageFormat.JPEG)))
        }
        root.put("parsed", parsed)

        // Complete dump of EVERY CameraCharacteristics key reported by the HAL
        val allKeys = JSONObject()
        for (key in chars.keys) {
            try {
                val value = chars.get(key)
                allKeys.put(key.name, serializeValue(value))
            } catch (e: Throwable) {
                allKeys.put(key.name, "ERROR: ${e.javaClass.simpleName}: ${e.message}")
            }
        }
        root.put("all_characteristics", allKeys)
        return root
    }

    fun serializeCaptureResult(result: CaptureResult): JSONObject {
        val root = JSONObject()

        val parsed = JSONObject()
        parsed.put("timestamp_ns", result.get(CaptureResult.SENSOR_TIMESTAMP))
        parsed.put("sensitivity", result.get(CaptureResult.SENSOR_SENSITIVITY))
        parsed.put(
            "post_raw_sensitivity_boost",
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                result.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST)
            } else {
                JSONObject.NULL
            }
        )
        parsed.put("exposure_time_ns", result.get(CaptureResult.SENSOR_EXPOSURE_TIME))
        parsed.put("frame_duration_ns", result.get(CaptureResult.SENSOR_FRAME_DURATION))
        parsed.put(
            "dynamic_black_level",
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                serializeValue(result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL))
            } else {
                JSONObject.NULL
            }
        )
        parsed.put(
            "dynamic_white_level",
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
            } else {
                JSONObject.NULL
            }
        )
        parsed.put(
            "noise_profile",
            serializeValue(result.get(CaptureResult.SENSOR_NOISE_PROFILE))
        )
        parsed.put(
            "neutral_color_point",
            serializeValue(result.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT))
        )
        parsed.put(
            "color_correction_gains",
            serializeValue(result.get(CaptureResult.COLOR_CORRECTION_GAINS))
        )
        parsed.put(
            "color_correction_transform",
            serializeValue(result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM))
        )
        parsed.put(
            "lens_shading_map",
            serializeValue(result.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP))
        )
        parsed.put(
            "tonemap_curve",
            serializeValue(result.get(CaptureResult.TONEMAP_CURVE))
        )
        parsed.put("focal_length", result.get(CaptureResult.LENS_FOCAL_LENGTH))
        parsed.put("aperture", result.get(CaptureResult.LENS_APERTURE))
        parsed.put("focus_distance", result.get(CaptureResult.LENS_FOCUS_DISTANCE))
        parsed.put("ae_mode", result.get(CaptureResult.CONTROL_AE_MODE))
        parsed.put("ae_state", result.get(CaptureResult.CONTROL_AE_STATE))
        parsed.put("ae_exposure_compensation", result.get(CaptureResult.CONTROL_AE_EXPOSURE_COMPENSATION))
        parsed.put("af_state", result.get(CaptureResult.CONTROL_AF_STATE))
        parsed.put("awb_mode", result.get(CaptureResult.CONTROL_AWB_MODE))
        parsed.put("awb_state", result.get(CaptureResult.CONTROL_AWB_STATE))
        parsed.put("scaler_crop_region", serializeValue(result.get(CaptureResult.SCALER_CROP_REGION)))
        root.put("parsed", parsed)

        // Complete dump of EVERY CaptureResult key reported by the HAL
        val allKeys = JSONObject()
        for (key in result.keys) {
            try {
                val value = result.get(key)
                allKeys.put(key.name, serializeValue(value))
            } catch (e: Throwable) {
                allKeys.put(key.name, "ERROR: ${e.javaClass.simpleName}: ${e.message}")
            }
        }
        root.put("all_capture_result", allKeys)
        return root
    }

    fun serializeValue(value: Any?): Any {
        if (value == null) return JSONObject.NULL
        return when (value) {
            is Boolean, is Int, is Long, is String -> value
            is Byte -> value.toInt()
            is Short -> value.toInt()
            is Float -> safeNumber(value.toDouble())
            is Double -> safeNumber(value)
            is Rational -> JSONObject().apply {
                put("num", value.numerator)
                put("den", value.denominator)
                put("float", safeNumber(value.toDouble()))
            }
            is ColorSpaceTransform -> {
                val rows = JSONArray()
                val rowsRational = JSONArray()
                for (r in 0 until 3) {
                    val rowF = JSONArray()
                    val rowR = JSONArray()
                    for (c in 0 until 3) {
                        val rat = value.getElement(c, r)
                        rowF.put(safeNumber(rat.toDouble()))
                        rowR.put(JSONArray().put(rat.numerator).put(rat.denominator))
                    }
                    rows.put(rowF)
                    rowsRational.put(rowR)
                }
                JSONObject().apply {
                    put("matrix", rows)
                    put("rationals", rowsRational)
                }
            }
            is RggbChannelVector -> JSONArray().apply {
                put(safeNumber(value.red.toDouble()))
                put(safeNumber(value.greenEven.toDouble()))
                put(safeNumber(value.greenOdd.toDouble()))
                put(safeNumber(value.blue.toDouble()))
            }
            is BlackLevelPattern -> {
                val arr = IntArray(4)
                value.copyTo(arr, 0)
                JSONArray().apply {
                    for (v in arr) put(v)
                }
            }
            is LensShadingMap -> {
                val floats = FloatArray(value.gainFactorCount)
                value.copyGainFactors(floats, 0)
                val data = JSONArray()
                for (f in floats) data.put(safeNumber(f.toDouble()))
                JSONObject().apply {
                    put("rows", value.rowCount)
                    put("cols", value.columnCount)
                    put("values_r_ge_go_b", data)
                }
            }
            is TonemapCurve -> {
                fun channelToArray(ch: Int): JSONArray {
                    val count = value.getPointCount(ch)
                    val arr = JSONArray()
                    for (i in 0 until count) {
                        val pt = value.getPoint(ch, i)
                        arr.put(JSONArray().put(safeNumber(pt.x.toDouble())).put(safeNumber(pt.y.toDouble())))
                    }
                    return arr
                }
                JSONObject().apply {
                    put("r", channelToArray(TonemapCurve.CHANNEL_RED))
                    put("g", channelToArray(TonemapCurve.CHANNEL_GREEN))
                    put("b", channelToArray(TonemapCurve.CHANNEL_BLUE))
                }
            }
            is Rect -> JSONObject().apply {
                put("left", value.left)
                put("top", value.top)
                put("right", value.right)
                put("bottom", value.bottom)
                put("width", value.width())
                put("height", value.height())
            }
            is Size -> JSONObject().apply {
                put("width", value.width)
                put("height", value.height)
            }
            is SizeF -> JSONObject().apply {
                put("width", safeNumber(value.width.toDouble()))
                put("height", safeNumber(value.height.toDouble()))
            }
            is Point -> JSONObject().apply {
                put("x", value.x)
                put("y", value.y)
            }
            is PointF -> JSONObject().apply {
                put("x", safeNumber(value.x.toDouble()))
                put("y", safeNumber(value.y.toDouble()))
            }
            is Range<*> -> JSONObject().apply {
                put("lower", serializeValue(value.lower))
                put("upper", serializeValue(value.upper))
            }
            is Pair<*, *> -> JSONArray().apply {
                put(serializeValue(value.first))
                put(serializeValue(value.second))
            }
            is MeteringRectangle -> JSONObject().apply {
                put("rect", serializeValue(value.rect))
                put("weight", value.meteringWeight)
            }
            is Face -> JSONObject().apply {
                put("id", value.id)
                put("score", value.score)
                put("bounds", serializeValue(value.bounds))
            }
            is StreamConfigurationMap -> {
                val obj = JSONObject()
                val formats = value.outputFormats
                val fmtArr = JSONArray()
                for (f in formats) fmtArr.put(f)
                obj.put("output_formats", fmtArr)
                obj.put("raw_sensor_sizes", serializeValue(value.getOutputSizes(ImageFormat.RAW_SENSOR)))
                obj.put("jpeg_sizes", serializeValue(value.getOutputSizes(ImageFormat.JPEG)))
                obj.put("yuv_420_888_sizes", serializeValue(value.getOutputSizes(ImageFormat.YUV_420_888)))
                obj
            }
            is IntArray -> JSONArray().apply { for (v in value) put(v) }
            is LongArray -> JSONArray().apply { for (v in value) put(v) }
            is FloatArray -> JSONArray().apply { for (v in value) put(safeNumber(v.toDouble())) }
            is DoubleArray -> JSONArray().apply { for (v in value) put(safeNumber(v)) }
            is ByteArray -> JSONArray().apply { for (v in value) put(v.toInt() and 0xFF) }
            is BooleanArray -> JSONArray().apply { for (v in value) put(v) }
            is ShortArray -> JSONArray().apply { for (v in value) put(v.toInt()) }
            is Array<*> -> JSONArray().apply { for (v in value) put(serializeValue(v)) }
            is List<*> -> JSONArray().apply { for (v in value) put(serializeValue(v)) }
            else -> value.toString()
        }
    }

    private fun safeNumber(d: Double): Any =
        if (d.isNaN() || d.isInfinite()) d.toString() else d
}
