package org.anyisp.viewfinder

import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.min

data class ViewfinderRenderState(
    val cfaOffsetX: Int = 0,
    val cfaOffsetY: Int = 0,
    val blackLevel: FloatArray = floatArrayOf(0f, 0f, 0f, 0f),
    val whiteLevel: Float = 1023f,
    val wbGains: FloatArray = floatArrayOf(1.6f, 1.0f, 1.6f),
    val ccmColMajor: FloatArray = floatArrayOf(
        1.62f, -0.22f, 0.04f,
        -0.52f, 1.44f, -0.42f,
        -0.10f, -0.22f, 1.38f,
    ),
    val exposureScale: Float = 1.0f,
    val contrast: Float = 1.0f,
    val lutStrength: Float = 1.0f,
    val lscEnabled: Boolean = true,
    val fastMode: Boolean = false,
    val splitX: Float = -1.0f,
    val sensorOrientation: Int = 90,
    val mirrorX: Boolean = false,
)

class RawFrameSlot(
    val width: Int,
    val height: Int,
    val buffer: ByteBuffer,
)

class RawIspRenderer(
    private val context: Context,
    private val onFpsUpdate: (Float, String) -> Unit,
) : GLSurfaceView.Renderer {

    companion object {
        private const val TAG = "RawIspRenderer"
        const val LSC_MAX_ENCODING = 4.0f
    }

    private var program = 0
    private var vao = 0
    private var vbo = 0
    private var rawTexId = 0
    private var lscTexId = 0
    private var lutTexId = 0

    // Uniform locations
    private var uScaleLoc = -1
    private var uRotModeLoc = -1
    private var uMirrorXLoc = -1
    private var uRawTexLoc = -1
    private var uLscTexLoc = -1
    private var uLut3DLoc = -1
    private var uRawSizeLoc = -1
    private var uCfaOffsetLoc = -1
    private var uBlackLevelLoc = -1
    private var uWhiteLevelLoc = -1
    private var uWbGainsLoc = -1
    private var uCcmLoc = -1
    private var uExposureScaleLoc = -1
    private var uContrastLoc = -1
    private var uLutStrengthLoc = -1
    private var uLscScaleLoc = -1
    private var uFastModeLoc = -1
    private var uSplitXLoc = -1

    private var surfaceW = 1
    private var surfaceH = 1
    private var allocatedRawW = 0
    private var allocatedRawH = 0
    private var hasLscTexture = false
    private var glRendererName = "GLES 3.0"

    @Volatile
    var maxTextureSize: Int = 4096
        private set

    // Double-buffered latest raw frame handoff
    private val frameLock = Any()
    private var pendingFrame: RawFrameSlot? = null
    private var frameDirty = false

    @Volatile
    var renderState: ViewfinderRenderState = ViewfinderRenderState()

    private val pendingLscGrid = AtomicReference<Triple<Int, Int, ByteArray>?>(null)
    private val pendingLutAsset = AtomicReference<String?>("luts/anyisp_natural.lut17")

    private val snapshotRequested = AtomicBoolean(false)
    private var snapshotCallback: ((Bitmap) -> Unit)? = null

    private var fpsFrameCount = 0
    private var fpsLastTimeNs = System.nanoTime()

    fun submitRawFrame(slot: RawFrameSlot) {
        synchronized(frameLock) {
            pendingFrame = slot
            frameDirty = true
        }
    }

    fun setLscGrid(rows: Int, cols: Int, rgba8Data: ByteArray?) {
        if (rgba8Data == null) {
            pendingLscGrid.set(Triple(1, 1, byteArrayOf(64, 64, 64, 64))) // 64/255 * 4.0 ~= 1.0
        } else {
            pendingLscGrid.set(Triple(rows, cols, rgba8Data))
        }
    }

    fun setLutAsset(assetPath: String) {
        pendingLutAsset.set(assetPath)
    }

    fun requestSnapshot(callback: (Bitmap) -> Unit) {
        snapshotCallback = callback
        snapshotRequested.set(true)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.04f, 0.05f, 0.07f, 1.0f)

        val maxTex = IntArray(1)
        GLES30.glGetIntegerv(GLES30.GL_MAX_TEXTURE_SIZE, maxTex, 0)
        maxTextureSize = maxTex[0].coerceAtLeast(2048)
        glRendererName = GLES30.glGetString(GLES30.GL_RENDERER) ?: "GLES 3.0"
        Log.i(TAG, "GL Renderer: $glRendererName, MAX_TEXTURE_SIZE=$maxTextureSize")

        program = buildProgram(RawIspShaders.VERTEX_SHADER, RawIspShaders.FRAGMENT_SHADER)
        cacheUniforms()
        setupQuad()
        createTextures()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceW = width.coerceAtLeast(1)
        surfaceH = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, surfaceW, surfaceH)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        if (program == 0) return

        // Upload pending 3D LUT asset if switched
        pendingLutAsset.getAndSet(null)?.let { uploadLut3DFromAsset(it) }

        // Upload pending LSC 2D grid if device/camera changed
        pendingLscGrid.getAndSet(null)?.let { (rows, cols, data) -> uploadLscGrid(rows, cols, data) }

        // Upload latest RAW16 frame if a new one arrived from Camera2
        synchronized(frameLock) {
            val frame = pendingFrame
            if (frame != null && frameDirty) {
                uploadRaw16(frame)
                frameDirty = false
            }
        }

        if (allocatedRawW <= 0 || allocatedRawH <= 0) return

        val st = renderState
        val rotMode = when (((st.sensorOrientation % 360) + 360) % 360) {
            90 -> 1
            180 -> 2
            270 -> 3
            else -> 0
        }
        val swapped = (rotMode == 1 || rotMode == 3)
        val dispW = if (swapped) allocatedRawH.toFloat() else allocatedRawW.toFloat()
        val dispH = if (swapped) allocatedRawW.toFloat() else allocatedRawH.toFloat()

        // Aspect-fit scaling in NDC
        val scale = min(surfaceW / dispW, surfaceH / dispH)
        val scaleX = (dispW * scale) / surfaceW
        val scaleY = (dispH * scale) / surfaceH

        GLES30.glUseProgram(program)
        GLES30.glUniform2f(uScaleLoc, scaleX, scaleY)
        GLES30.glUniform1i(uRotModeLoc, rotMode)
        GLES30.glUniform1i(uMirrorXLoc, if (st.mirrorX) 1 else 0)
        GLES30.glUniform2i(uRawSizeLoc, allocatedRawW, allocatedRawH)
        GLES30.glUniform2i(uCfaOffsetLoc, st.cfaOffsetX, st.cfaOffsetY)
        GLES30.glUniform4fv(uBlackLevelLoc, 1, st.blackLevel, 0)
        GLES30.glUniform1f(uWhiteLevelLoc, st.whiteLevel)
        GLES30.glUniform3fv(uWbGainsLoc, 1, st.wbGains, 0)
        GLES30.glUniformMatrix3fv(uCcmLoc, 1, false, st.ccmColMajor, 0)
        GLES30.glUniform1f(uExposureScaleLoc, st.exposureScale)
        GLES30.glUniform1f(uContrastLoc, st.contrast)
        GLES30.glUniform1f(uLutStrengthLoc, st.lutStrength)
        GLES30.glUniform1f(uLscScaleLoc, if (st.lscEnabled && hasLscTexture) LSC_MAX_ENCODING else 0.0f)
        GLES30.glUniform1i(uFastModeLoc, if (st.fastMode) 1 else 0)
        GLES30.glUniform1f(uSplitXLoc, st.splitX)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTexId)
        GLES30.glUniform1i(uRawTexLoc, 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTexId)
        GLES30.glUniform1i(uLscTexLoc, 1)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
        GLES30.glUniform1i(uLut3DLoc, 2)

        GLES30.glBindVertexArray(vao)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glBindVertexArray(0)

        // Optional framebuffer readback on snapshot button tap
        if (snapshotRequested.compareAndSet(true, false)) {
            captureFramebufferBitmap()?.let { bmp ->
                snapshotCallback?.invoke(bmp)
            }
            snapshotCallback = null
        }

        // Track live FPS every ~0.5s
        fpsFrameCount++
        val now = System.nanoTime()
        val elapsedNs = now - fpsLastTimeNs
        if (elapsedNs >= 500_000_000L) {
            val fps = fpsFrameCount * 1e9f / elapsedNs
            fpsFrameCount = 0
            fpsLastTimeNs = now
            onFpsUpdate(fps, glRendererName)
        }
    }

    private fun uploadRaw16(frame: RawFrameSlot) {
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTexId)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 2)
        frame.buffer.rewind()
        if (frame.width != allocatedRawW || frame.height != allocatedRawH) {
            GLES30.glTexImage2D(
                GLES30.GL_TEXTURE_2D,
                0,
                GLES30.GL_R16UI,
                frame.width,
                frame.height,
                0,
                GLES30.GL_RED_INTEGER,
                GLES30.GL_UNSIGNED_SHORT,
                frame.buffer,
            )
            allocatedRawW = frame.width
            allocatedRawH = frame.height
        } else {
            GLES30.glTexSubImage2D(
                GLES30.GL_TEXTURE_2D,
                0,
                0,
                0,
                frame.width,
                frame.height,
                GLES30.GL_RED_INTEGER,
                GLES30.GL_UNSIGNED_SHORT,
                frame.buffer,
            )
        }
    }

    private fun uploadLscGrid(rows: Int, cols: Int, rgba8Data: ByteArray) {
        val buf = ByteBuffer.allocateDirect(rgba8Data.size).apply {
            put(rgba8Data)
            rewind()
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTexId)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA8,
            cols,
            rows,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            buf,
        )
        hasLscTexture = (rows > 1 && cols > 1)
    }

    private fun uploadLut3DFromAsset(assetPath: String) {
        try {
            val rgbBytes = context.assets.open(assetPath).use { it.readBytes() }
            val d = 17
            val nVox = d * d * d
            if (rgbBytes.size != nVox * 3) {
                Log.e(TAG, "Unexpected LUT size for $assetPath: ${rgbBytes.size}")
                return
            }
            // Expand RGB8 -> RGBA8 (4-byte aligned for rock-solid Adreno 304 compatibility)
            val rgbaBuf = ByteBuffer.allocateDirect(nVox * 4)
            var si = 0
            for (i in 0 until nVox) {
                rgbaBuf.put(rgbBytes[si++])
                rgbaBuf.put(rgbBytes[si++])
                rgbaBuf.put(rgbBytes[si++])
                rgbaBuf.put(255.toByte())
            }
            rgbaBuf.rewind()

            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
            GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
            GLES30.glTexImage3D(
                GLES30.GL_TEXTURE_3D,
                0,
                GLES30.GL_RGBA8,
                d,
                d,
                d,
                0,
                GLES30.GL_RGBA,
                GLES30.GL_UNSIGNED_BYTE,
                rgbaBuf,
            )
            Log.i(TAG, "Uploaded 17^3 3D LUT asset: $assetPath")
        } catch (e: Throwable) {
            Log.e(TAG, "Failed loading 3D LUT asset $assetPath", e)
        }
    }

    private fun captureFramebufferBitmap(): Bitmap? {
        return try {
            val w = surfaceW
            val h = surfaceH
            val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
            GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
            val pixels = IntArray(w * h)
            buf.asIntBuffer().get(pixels)
            // Flip vertically (OpenGL origin is bottom-left) and convert RGBA -> ARGB
            val out = IntArray(w * h)
            for (y in 0 until h) {
                val srcRow = (h - 1 - y) * w
                val dstRow = y * w
                for (x in 0 until w) {
                    val rgba = pixels[srcRow + x]
                    val r = rgba and 0xFF
                    val g = (rgba ushr 8) and 0xFF
                    val b = (rgba ushr 16) and 0xFF
                    val a = (rgba ushr 24) and 0xFF
                    out[dstRow + x] = (a shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
        } catch (e: Throwable) {
            Log.e(TAG, "Framebuffer snapshot failed", e)
            null
        }
    }

    private fun createTextures() {
        val ids = IntArray(3)
        GLES30.glGenTextures(3, ids, 0)
        rawTexId = ids[0]
        lscTexId = ids[1]
        lutTexId = ids[2]

        // 1. RAW16 integer texture (nearest sampling required for integer formats in GLES 3.0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, rawTexId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

        // 2. LSC 4-channel RGBA8 2D texture (hardware bilinear)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, lscTexId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        uploadLscGrid(1, 1, byteArrayOf(64, 64, 64, 64))

        // 3. 17x17x17 RGBA8 3D LUT texture (hardware trilinear!)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES30.GL_CLAMP_TO_EDGE)
    }

    private fun setupQuad() {
        val quad = floatArrayOf(
            -1f, -1f,
            1f, -1f,
            -1f, 1f,
            1f, 1f,
        )
        val fb: FloatBuffer = ByteBuffer.allocateDirect(quad.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .put(quad)
        fb.position(0)

        val vaoArr = IntArray(1)
        val vboArr = IntArray(1)
        GLES30.glGenVertexArrays(1, vaoArr, 0)
        GLES30.glGenBuffers(1, vboArr, 0)
        vao = vaoArr[0]
        vbo = vboArr[0]

        GLES30.glBindVertexArray(vao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, quad.size * 4, fb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 8, 0)
        GLES30.glBindVertexArray(0)
    }

    private fun cacheUniforms() {
        uScaleLoc = GLES30.glGetUniformLocation(program, "uScale")
        uRotModeLoc = GLES30.glGetUniformLocation(program, "uRotMode")
        uMirrorXLoc = GLES30.glGetUniformLocation(program, "uMirrorX")
        uRawTexLoc = GLES30.glGetUniformLocation(program, "uRawTex")
        uLscTexLoc = GLES30.glGetUniformLocation(program, "uLscTex")
        uLut3DLoc = GLES30.glGetUniformLocation(program, "uLut3D")
        uRawSizeLoc = GLES30.glGetUniformLocation(program, "uRawSize")
        uCfaOffsetLoc = GLES30.glGetUniformLocation(program, "uCfaOffset")
        uBlackLevelLoc = GLES30.glGetUniformLocation(program, "uBlackLevel")
        uWhiteLevelLoc = GLES30.glGetUniformLocation(program, "uWhiteLevel")
        uWbGainsLoc = GLES30.glGetUniformLocation(program, "uWbGains")
        uCcmLoc = GLES30.glGetUniformLocation(program, "uCcm")
        uExposureScaleLoc = GLES30.glGetUniformLocation(program, "uExposureScale")
        uContrastLoc = GLES30.glGetUniformLocation(program, "uContrast")
        uLutStrengthLoc = GLES30.glGetUniformLocation(program, "uLutStrength")
        uLscScaleLoc = GLES30.glGetUniformLocation(program, "uLscScale")
        uFastModeLoc = GLES30.glGetUniformLocation(program, "uFastMode")
        uSplitXLoc = GLES30.glGetUniformLocation(program, "uSplitX")
    }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, src)
        GLES30.glCompileShader(shader)
        val ok = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(shader)
            GLES30.glDeleteShader(shader)
            throw RuntimeException("Shader compile failed ($type): $log")
        }
        return shader
    }

    private fun buildProgram(vertSrc: String, fragSrc: String): Int {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vertSrc)
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fragSrc)
        val prog = GLES30.glCreateProgram()
        GLES30.glAttachShader(prog, vs)
        GLES30.glAttachShader(prog, fs)
        GLES30.glLinkProgram(prog)
        val ok = IntArray(1)
        GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, ok, 0)
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        if (ok[0] == 0) {
            val log = GLES30.glGetProgramInfoLog(prog)
            GLES30.glDeleteProgram(prog)
            throw RuntimeException("Program link failed: $log")
        }
        return prog
    }
}
