package org.anyisp.viewfinder

object RawIspShaders {

    val VERTEX_SHADER: String = """
        #version 300 es
        precision highp float;

        layout(location = 0) in vec2 aPos;

        uniform vec2 uScale;    // aspect-fit scale in NDC
        uniform int uRotMode;   // 0=0deg, 1=90deg, 2=180deg, 3=270deg CW
        uniform int uMirrorX;   // 1 for front camera mirror

        out vec2 vSensorUv;
        out vec2 vScreenUv;

        void main() {
            gl_Position = vec4(aPos * uScale, 0.0, 1.0);
            // Screen UV with (0,0) top-left, (1,1) bottom-right
            vec2 p = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
            vScreenUv = p;
            if (uMirrorX == 1) {
                p.x = 1.0 - p.x;
            }
            if (uRotMode == 1) {
                vSensorUv = vec2(p.y, 1.0 - p.x);
            } else if (uRotMode == 2) {
                vSensorUv = vec2(1.0 - p.x, 1.0 - p.y);
            } else if (uRotMode == 3) {
                vSensorUv = vec2(1.0 - p.y, p.x);
            } else {
                vSensorUv = p;
            }
        }
    """.trimIndent()

    /**
     * Single-pass OpenGL ES 3.0 RAW Bayer ISP fragment shader.
     * Compatible with Adreno 304 (MSM8909) and all GLES 3.0+ GPUs:
     *   - Uses GL_R16UI (usampler2D) for zero-conversion 16-bit Bayer input
     *   - Uses GL_RGBA8 (sampler2D * 4.0) for hardware-bilinear 4-channel LSC
     *   - Uses GL_RGBA8 (sampler3D, 17x17x17) for 1-instruction hardware trilinear 3D LUT
     *   - Supports all 4 Bayer CFAs via uCfaOffset (0,0)=RGGB, (1,0)=GRBG, (0,1)=GBRG, (1,1)=BGGR
     *   - Supports both Malvar-He-Cutler 5x5 HQ demosaicing and 4-tap Fast 2x2 mode (for MSM8909)
     */
    val FRAGMENT_SHADER: String = """
        #version 300 es
        precision highp float;
        precision highp int;
        precision highp usampler2D;
        precision mediump sampler2D;
        precision mediump sampler3D;

        in vec2 vSensorUv;
        in vec2 vScreenUv;

        uniform usampler2D uRawTex;
        uniform sampler2D uLscTex;
        uniform sampler3D uLut3D;

        uniform ivec2 uRawSize;        // (width, height) of uploaded GL_R16UI texture
        uniform ivec2 uCfaOffset;      // shift to canonical RGGB: RGGB(0,0), GRBG(1,0), GBRG(0,1), BGGR(1,1)
        uniform vec4 uBlackLevel;      // per canonical [R, Gr, Gb, B] black level
        uniform float uWhiteLevel;
        uniform vec3 uWbGains;         // (g_R, 1.0, g_B)
        uniform mat3 uCcm;             // column-major 3x3 Camera_RGB_WB -> Linear sRGB
        uniform float uExposureScale;  // 2^(ev_total)
        uniform float uContrast;       // DSLR S-curve strength (default 1.0)
        uniform float uLutStrength;    // 0.0 = off, 1.0 = full trained 3D LUT
        uniform float uLscScale;       // 4.0 when LSC enabled (decodes RGBA8 [0..1] -> [0..4]), 0.0 when disabled
        uniform int uFastMode;         // 0 = Malvar-He-Cutler 5x5 (HQ), 1 = Fast 2x2 (MSM8909)
        uniform float uSplitX;         // < 0 disabled; [0..1] shows raw baseline on left, AnyISP on right

        out vec4 fragColor;

        // Avoids dynamic vec4 indexing for maximum compatibility on older Adreno 304 compilers
        float pick4(vec4 v, int ch) {
            if (ch == 0) return v.r;
            if (ch == 1) return v.g;
            if (ch == 2) return v.b;
            return v.a;
        }

        // Returns normalized [0..1] sensor value with BL subtraction and optional 4-channel LSC
        float fetchNorm(ivec2 p, vec4 lscGains, bool applyLsc) {
            ivec2 cp = clamp(p, ivec2(0), uRawSize - ivec2(1));
            float rawVal = float(texelFetch(uRawTex, cp, 0).r);
            ivec2 b = (cp + uCfaOffset) & ivec2(1);
            int ch = (b.y << 1) | b.x; // 0=R, 1=Gr, 2=Gb, 3=B
            float bl = pick4(uBlackLevel, ch);
            float v = max(rawVal - bl, 0.0) / max(uWhiteLevel - bl, 1.0);
            if (applyLsc) {
                v *= pick4(lscGains, ch);
            }
            return v;
        }

        // Ultra-fast 4-tap 2x2 Bayer demosaic (ideal for MSM8909 / Adreno 304)
        vec3 demosaicFast2x2(ivec2 p, vec4 lscGains, bool applyLsc, out float preWbMax) {
            // Find top-left R pixel of enclosing canonical RGGB 2x2 block
            ivec2 shifted = p + uCfaOffset;
            ivec2 base = (shifted & ~ivec2(1)) - uCfaOffset;
            float r  = fetchNorm(base + ivec2(0, 0), lscGains, applyLsc);
            float gr = fetchNorm(base + ivec2(1, 0), lscGains, applyLsc);
            float gb = fetchNorm(base + ivec2(0, 1), lscGains, applyLsc);
            float b  = fetchNorm(base + ivec2(1, 1), lscGains, applyLsc);
            float g  = 0.5 * (gr + gb);
            preWbMax = max(max(r, b), max(gr, gb));
            return vec3(r, g, b);
        }

        // Malvar-He-Cutler 5x5 gradient-corrected linear Bayer demosaicing (sharp, low zippering)
        vec3 demosaicMalvar5x5(ivec2 p, vec4 lscGains, bool applyLsc, out float preWbMax) {
            ivec2 phase = (p + uCfaOffset) & ivec2(1);
            float C  = fetchNorm(p, lscGains, applyLsc);
            float N  = fetchNorm(p + ivec2( 0, -1), lscGains, applyLsc);
            float S  = fetchNorm(p + ivec2( 0,  1), lscGains, applyLsc);
            float W  = fetchNorm(p + ivec2(-1,  0), lscGains, applyLsc);
            float E  = fetchNorm(p + ivec2( 1,  0), lscGains, applyLsc);
            float NW = fetchNorm(p + ivec2(-1, -1), lscGains, applyLsc);
            float NE = fetchNorm(p + ivec2( 1, -1), lscGains, applyLsc);
            float SW = fetchNorm(p + ivec2(-1,  1), lscGains, applyLsc);
            float SE = fetchNorm(p + ivec2( 1,  1), lscGains, applyLsc);
            float N2 = fetchNorm(p + ivec2( 0, -2), lscGains, applyLsc);
            float S2 = fetchNorm(p + ivec2( 0,  2), lscGains, applyLsc);
            float W2 = fetchNorm(p + ivec2(-2,  0), lscGains, applyLsc);
            float E2 = fetchNorm(p + ivec2( 2,  0), lscGains, applyLsc);

            preWbMax = max(C, max(max(N, S), max(W, E)));

            float crossSum = N + S + W + E;
            float diagSum  = NW + NE + SW + SE;
            float farSum   = N2 + S2 + W2 + E2;

            vec3 rgb;
            if (phase.x == 0 && phase.y == 0) {
                // At R pixel
                float g = (4.0 * C + 2.0 * crossSum - farSum) * 0.125;
                float b = (6.0 * C + 2.0 * diagSum - 1.5 * farSum) * 0.125;
                rgb = vec3(C, g, b);
            } else if (phase.x == 1 && phase.y == 1) {
                // At B pixel
                float g = (4.0 * C + 2.0 * crossSum - farSum) * 0.125;
                float r = (6.0 * C + 2.0 * diagSum - 1.5 * farSum) * 0.125;
                rgb = vec3(r, g, C);
            } else if (phase.x == 1 && phase.y == 0) {
                // At Gr pixel (R horizontal, B vertical)
                float r = (5.0 * C + 4.0 * (W + E) - (diagSum + W2 + E2) + 0.5 * (N2 + S2)) * 0.125;
                float b = (5.0 * C + 4.0 * (N + S) - (diagSum + N2 + S2) + 0.5 * (W2 + E2)) * 0.125;
                rgb = vec3(r, C, b);
            } else {
                // At Gb pixel (R vertical, B horizontal)
                float r = (5.0 * C + 4.0 * (N + S) - (diagSum + N2 + S2) + 0.5 * (W2 + E2)) * 0.125;
                float b = (5.0 * C + 4.0 * (W + E) - (diagSum + W2 + E2) + 0.5 * (N2 + S2)) * 0.125;
                rgb = vec3(r, C, b);
            }
            return max(rgb, vec3(0.0));
        }

        vec3 linearToSrgb(vec3 x) {
            vec3 lo = 12.92 * x;
            vec3 hi = 1.055 * pow(max(x, vec3(1e-7)), vec3(1.0 / 2.4)) - 0.055;
            return mix(lo, hi, step(vec3(0.0031308), x));
        }

        void main() {
            // Draw crisp cyan divider in split-screen compare mode
            if (uSplitX >= 0.0 && abs(vScreenUv.x - uSplitX) < 0.003) {
                fragColor = vec4(0.0, 0.90, 1.0, 1.0);
                return;
            }

            ivec2 px = ivec2(vSensorUv * vec2(uRawSize));
            bool rawSide = (uSplitX >= 0.0 && vScreenUv.x < uSplitX);

            if (rawSide) {
                // Left side in split compare: raw uncalibrated sensor (no LSC, no CCM, no 3D LUT)
                float preMax = 0.0;
                vec3 rawRgb = demosaicFast2x2(px, vec4(1.0), false, preMax);
                vec3 srgbRaw = linearToSrgb(clamp(rawRgb * uExposureScale, 0.0, 1.0));
                fragColor = vec4(srgbRaw, 1.0);
                return;
            }

            bool applyLsc = (uLscScale > 0.01);
            vec4 lscGains = applyLsc ? (texture(uLscTex, vSensorUv) * uLscScale) : vec4(1.0);

            float preWbMax = 0.0;
            vec3 camRgb = (uFastMode == 1)
                ? demosaicFast2x2(px, lscGains, applyLsc, preWbMax)
                : demosaicMalvar5x5(px, lscGains, applyLsc, preWbMax);

            // Apply White Balance gains
            vec3 camWb = camRgb * uWbGains;

            // Highlight clip protection: smoothly desaturate near sensor saturation to prevent magenta blowouts
            float clipT = smoothstep(0.90, 0.99, preWbMax);
            if (clipT > 0.0) {
                float neutralHi = max(camWb.g, max(camWb.r, camWb.b));
                camWb = mix(camWb, vec3(neutralHi), clipT);
            }

            // Stage 4: 3x3 CCM -> Linear sRGB
            vec3 linSrgb = max(uCcm * camWb, vec3(0.0)) * uExposureScale;

            // DSLR photographic black-point toe + midtone contrast (matches AnyISP Stage 4)
            if (uContrast > 0.001) {
                float toe = min(0.015 * uContrast, 0.04);
                linSrgb = max(linSrgb - vec3(toe), vec3(0.0)) / (1.0 - toe);
                linSrgb = pow(max(linSrgb, vec3(1e-7)), vec3(1.0 + 0.12 * uContrast));
            }

            // Smooth highlight shoulder + exact sRGB OETF
            vec3 rolled = clamp((linSrgb * 1.16) / (vec3(1.0) + 0.16 * linSrgb), 0.0, 1.0);
            vec3 srgb = clamp(linearToSrgb(rolled), 0.0, 1.0);

            // Hardware-accelerated 17x17x17 3D LUT lookup (1 texture op on GLES 3.0!)
            if (uLutStrength > 0.001) {
                vec3 lutCoord = (srgb * 16.0 + 0.5) / 17.0;
                vec3 lutRgb = texture(uLut3D, lutCoord).rgb;
                srgb = mix(srgb, lutRgb, uLutStrength);
            }

            fragColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
        }
    """.trimIndent()
}
