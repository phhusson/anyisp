package org.anyisp.capture

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

class SessionManager(private val context: Context) {

    var currentSessionDir: File? = null
        private set

    var currentCameraId: String? = null
        private set

    // categoryId -> list of saved shot basenames
    private val capturedByCategory = linkedMapOf<String, MutableList<String>>()
    private val skippedCategories = linkedSetOf<String>()

    fun sessionsRootDir(): File {
        val dir = context.getExternalFilesDir("sessions")
            ?: File(context.filesDir, "sessions")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun startNewSession(
        cameraId: String,
        characteristics: CameraCharacteristics,
        cameraInventory: JSONArray,
    ): File {
        capturedByCategory.clear()
        skippedCategories.clear()
        currentCameraId = cameraId

        val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val (resolvedManuf, resolvedModel, resolvedDevice) = Camera2JsonSerializer.resolveDeviceIdentity()
        val slug = listOf(resolvedManuf, resolvedModel, resolvedDevice)
            .map { sanitize(it) }
            .filter { it.isNotEmpty() }
            .distinct()
            .joinToString("_")
            .ifEmpty { "unknown_device" }
        val folderName = "${slug}_cam${sanitize(cameraId)}_${ts}"
        val dir = File(sessionsRootDir(), folderName)
        dir.mkdirs()
        currentSessionDir = dir

        File(dir, "device_characteristics.json").writeText(
            Camera2JsonSerializer.serializeCharacteristics(cameraId, characteristics).toString(2)
        )
        File(dir, "camera_inventory.json").writeText(
            JSONObject().apply {
                put("device", Camera2JsonSerializer.buildDeviceInfoJson())
                put("cameras", cameraInventory)
            }.toString(2)
        )
        writeSessionInfo()
        return dir
    }

    fun recordShot(categoryId: String, basename: String) {
        skippedCategories.remove(categoryId)
        val list = capturedByCategory.getOrPut(categoryId) { mutableListOf() }
        if (!list.contains(basename)) list.add(basename)
        writeSessionInfo()
    }

    fun markSkipped(categoryId: String) {
        if (shotCount(categoryId) == 0) {
            skippedCategories.add(categoryId)
            writeSessionInfo()
        }
    }

    fun shotCount(categoryId: String): Int = capturedByCategory[categoryId]?.size ?: 0

    fun isCompleted(categoryId: String): Boolean = shotCount(categoryId) > 0

    fun isSkipped(categoryId: String): Boolean = skippedCategories.contains(categoryId)

    fun completedChecklistCount(): Int =
        CaptureChecklist.items.count { isCompleted(it.categoryId) }

    fun nextExtraIndex(): Int = shotCount("extra") + 1

    fun writeSessionInfo() {
        val dir = currentSessionDir ?: return
        val info = JSONObject()
        info.put("schema_version", 1)
        info.put("app_package", "org.anyisp.capture")
        info.put("app_version", "0.1.2")
        info.put("session_name", dir.name)
        info.put("camera_id", currentCameraId)
        val utcFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        info.put("updated_utc", utcFmt.format(Date()))
        info.put("device", Camera2JsonSerializer.buildDeviceInfoJson())

        val checklistObj = JSONObject()
        for (item in CaptureChecklist.items) {
            val entry = JSONObject()
            entry.put("index", item.index)
            entry.put("title", item.title)
            entry.put("optional", item.optional)
            entry.put("skipped", isSkipped(item.categoryId))
            entry.put("shots", JSONArray(capturedByCategory[item.categoryId] ?: emptyList<String>()))
            checklistObj.put(item.categoryId, entry)
        }
        info.put("checklist", checklistObj)
        File(dir, "session_info.json").writeText(info.toString(2))
    }

    private fun sanitize(s: String?): String {
        if (s.isNullOrBlank()) return ""
        return s.lowercase(Locale.US)
            .replace(Regex("[^a-z0-9]+"), "_")
            .trim('_')
    }
}
