package org.anyisp.viewfinder

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    companion object {
        private const val REQ_CAMERA = 2001
    }

    private lateinit var spinnerCamera: Spinner
    private lateinit var tvProfileBadge: TextView
    private lateinit var glSurfaceView: GLSurfaceView
    private lateinit var tvHud: TextView
    private lateinit var tvSplitHint: TextView
    private lateinit var btnMode: Button
    private lateinit var btnLsc: Button
    private lateinit var btnLut: Button
    private lateinit var btnAwb: Button
    private lateinit var btnSplit: Button
    private lateinit var tvEv: TextView
    private lateinit var seekEv: SeekBar
    private lateinit var tvContrast: TextView
    private lateinit var seekContrast: SeekBar
    private lateinit var btnSnap: Button

    private lateinit var renderer: RawIspRenderer
    private lateinit var camera: ViewfinderCamera

    private var cameras: List<ViewfinderCameraOption> = emptyList()
    private var selectedCamera: ViewfinderCameraOption? = null
    private var suppressSpinner = false

    private var lastFps = 0f
    private var lastGpuName = "GLES 3.0"
    private var lastHud: ViewfinderHudInfo? = null
    private var lutCycle = 0 // 0=Natural, 1=Vivid, 2=Off

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        spinnerCamera = findViewById(R.id.spinnerCamera)
        tvProfileBadge = findViewById(R.id.tvProfileBadge)
        glSurfaceView = findViewById(R.id.glSurfaceView)
        tvHud = findViewById(R.id.tvHud)
        tvSplitHint = findViewById(R.id.tvSplitHint)
        btnMode = findViewById(R.id.btnMode)
        btnLsc = findViewById(R.id.btnLsc)
        btnLut = findViewById(R.id.btnLut)
        btnAwb = findViewById(R.id.btnAwb)
        btnSplit = findViewById(R.id.btnSplit)
        tvEv = findViewById(R.id.tvEv)
        seekEv = findViewById(R.id.seekEv)
        tvContrast = findViewById(R.id.tvContrast)
        seekContrast = findViewById(R.id.seekContrast)
        btnSnap = findViewById(R.id.btnSnap)

        renderer = RawIspRenderer(this) { fps, gpuName ->
            lastFps = fps
            lastGpuName = gpuName
            runOnUiThread { renderHudText() }
        }

        glSurfaceView.setEGLContextClientVersion(3)
        glSurfaceView.setRenderer(renderer)
        glSurfaceView.renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY

        camera = ViewfinderCamera(
            context = this,
            renderer = renderer,
            onRequestRender = { glSurfaceView.requestRender() },
            onHudUpdate = { info ->
                lastHud = info
                runOnUiThread { renderHudText() }
            },
            onStatus = { msg -> runOnUiThread { tvHud.text = msg } },
        )

        // Interactive split-screen drag across the live GLES viewfinder
        glSurfaceView.setOnTouchListener { v, ev ->
            if (camera.splitX >= 0f && v.width > 0) {
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                        camera.splitX = (ev.x / v.width).coerceIn(0.05f, 0.95f)
                        camera.pushRenderState()
                        return@setOnTouchListener true
                    }
                }
            }
            false
        }

        setupControls()

        if (hasCameraPermission()) {
            initCameras()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        glSurfaceView.onResume()
        camera.startThread()
        if (hasCameraPermission() && selectedCamera != null) {
            openActiveCamera()
        }
    }

    override fun onPause() {
        camera.stopThread()
        glSurfaceView.onPause()
        super.onPause()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CAMERA && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            initCameras()
        } else {
            tvHud.text = "Camera permission denied."
        }
    }

    private fun initCameras() {
        cameras = camera.discoverRawCameras()
        if (cameras.isEmpty()) {
            tvHud.text = "No Camera2 RAW_SENSOR cameras found on this device."
            btnSnap.isEnabled = false
            return
        }

        suppressSpinner = true
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, cameras.map { it.label() }).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        spinnerCamera.adapter = adapter
        spinnerCamera.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (suppressSpinner) {
                    suppressSpinner = false
                    return
                }
                val chosen = cameras.getOrNull(position) ?: return
                if (chosen.cameraId != selectedCamera?.cameraId) {
                    selectedCamera = chosen
                    openActiveCamera()
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        selectedCamera = cameras.first()
        openActiveCamera()
    }

    private fun openActiveCamera() {
        val opt = selectedCamera ?: return
        val profile = DeviceProfileLoader.loadForCamera(this, opt.cameraId)
        if (profile != null) {
            val tierStr = if (profile.ccms.isNotEmpty()) "Tier 2" else "Tier 1"
            tvProfileBadge.text = "$tierStr ✓"
            tvProfileBadge.setBackgroundColor(Color.parseColor("#238636"))
        } else {
            tvProfileBadge.text = "Tier 0"
            tvProfileBadge.setBackgroundColor(Color.parseColor("#6E7681"))
        }
        configureEvSlider(opt)
        camera.openCamera(opt, profile)
    }

    private fun configureEvSlider(opt: ViewfinderCameraOption) {
        val lo = opt.aeCompRange.lower
        val hi = opt.aeCompRange.upper
        val span = hi - lo
        if (span <= 0) {
            seekEv.isEnabled = false
            tvEv.text = "EV  N/A"
            return
        }
        seekEv.isEnabled = true
        seekEv.max = span
        seekEv.progress = (0 - lo).coerceIn(0, span)
        tvEv.text = "EV  0.0"
        seekEv.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val idx = lo + progress
                tvEv.text = String.format(Locale.US, "EV %+.1f", idx * opt.aeCompStep)
                if (fromUser) camera.setExposureCompensation(idx)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
    }

    private fun setupControls() {
        btnMode.setOnClickListener {
            camera.fastMode = !camera.fastMode
            btnMode.text = if (camera.fastMode) "Fast 2x2" else "HQ 5x5"
            btnMode.backgroundTintList = ColorStateList.valueOf(
                Color.parseColor(if (camera.fastMode) "#9E6A03" else "#1F6FEB")
            )
            camera.pushRenderState()
        }

        btnLsc.setOnClickListener {
            camera.lscEnabled = !camera.lscEnabled
            btnLsc.text = if (camera.lscEnabled) "LSC ON" else "LSC OFF"
            btnLsc.backgroundTintList = ColorStateList.valueOf(
                Color.parseColor(if (camera.lscEnabled) "#238636" else "#2B3342")
            )
            camera.pushRenderState()
        }

        btnLut.setOnClickListener {
            lutCycle = (lutCycle + 1) % 3
            when (lutCycle) {
                0 -> {
                    renderer.setLutAsset("luts/anyisp_natural.lut17")
                    camera.lutStrength = 1.0f
                    btnLut.text = "LUT:Nat"
                    btnLut.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#238636"))
                }
                1 -> {
                    renderer.setLutAsset("luts/anyisp_vivid.lut17")
                    camera.lutStrength = 1.0f
                    btnLut.text = "LUT:Viv"
                    btnLut.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#8957E5"))
                }
                else -> {
                    camera.lutStrength = 0.0f
                    btnLut.text = "LUT:Off"
                    btnLut.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#2B3342"))
                }
            }
            camera.pushRenderState()
        }

        btnAwb.setOnClickListener {
            camera.awbMode = when (camera.awbMode) {
                AwbMode.ANYISP -> AwbMode.OEM
                AwbMode.OEM -> AwbMode.LOCKED
                AwbMode.LOCKED -> AwbMode.ANYISP
            }
            val (label, col) = when (camera.awbMode) {
                AwbMode.ANYISP -> "AWB:ISP" to "#238636"
                AwbMode.OEM -> "AWB:OEM" to "#1F6FEB"
                AwbMode.LOCKED -> "AWB:Lck" to "#9E6A03"
            }
            btnAwb.text = label
            btnAwb.backgroundTintList = ColorStateList.valueOf(Color.parseColor(col))
            camera.pushRenderState()
        }

        btnSplit.setOnClickListener {
            val enabled = camera.splitX < 0f
            camera.splitX = if (enabled) 0.5f else -1.0f
            btnSplit.backgroundTintList = ColorStateList.valueOf(
                Color.parseColor(if (enabled) "#00838F" else "#2B3342")
            )
            tvSplitHint.visibility = if (enabled) View.VISIBLE else View.GONE
            camera.pushRenderState()
        }

        seekContrast.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val c = progress / 100.0f
                tvContrast.text = String.format(Locale.US, "CTR %.2f", c)
                camera.contrast = c
                camera.pushRenderState()
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        btnSnap.setOnClickListener {
            val snapDir = getExternalFilesDir("snapshots") ?: File(filesDir, "snapshots")
            snapDir.mkdirs()
            val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val pngFile = File(snapDir, "anyisp_vf_${ts}.png")
            val rawFile = File(snapDir, "anyisp_vf_${ts}.raw16")

            camera.saveLatestRaw16(rawFile)
            renderer.requestSnapshot { bmp ->
                Thread {
                    try {
                        FileOutputStream(pngFile).use { fos ->
                            bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
                        }
                        bmp.recycle()
                        runOnUiThread {
                            Toast.makeText(this, "Saved ${pngFile.name}", Toast.LENGTH_SHORT).show()
                        }
                    } catch (e: Throwable) {
                        runOnUiThread {
                            Toast.makeText(this, "Save failed: ${e.message}", Toast.LENGTH_SHORT).show()
                        }
                    }
                }.start()
            }
            glSurfaceView.requestRender()
        }
    }

    private fun renderHudText() {
        val h = lastHud
        if (h == null) {
            tvHud.text = String.format(Locale.US, "%.1f FPS · %s", lastFps, lastGpuName)
            return
        }
        val expStr = h.exposureNs?.let { ns ->
            val s = ns / 1e9
            if (s >= 0.5) String.format(Locale.US, "%.2fs", s)
            else if (s > 0.0) String.format(Locale.US, "1/%.0f", 1.0 / s)
            else "--"
        } ?: "--"
        val resTag = if (h.decimated2x) "${h.uploadedW}x${h.uploadedH} (2x)" else "${h.uploadedW}x${h.uploadedH}"
        tvHud.text = String.format(
            Locale.US,
            "%.1f FPS · %s\n%s · ISO %s · %s · %.0fK (R=%.2f B=%.2f)",
            lastFps,
            lastGpuName,
            resTag,
            h.iso?.toString() ?: "--",
            expStr,
            h.cctK,
            h.gR,
            h.gB,
        )
    }
}
