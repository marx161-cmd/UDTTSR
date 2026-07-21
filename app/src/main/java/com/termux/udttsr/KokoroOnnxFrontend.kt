package com.termux.udttsr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.roundToInt

class BucketOverflowException(message: String) : Exception(message)

class KokoroOnnxFrontend(private val context: Context) : AutoCloseable {
    private val env: OrtEnvironment
    private val encoder: OrtSession
    private val prosody: OrtSession
    private val har: OrtSession
    private val vocab: Map<Int, Int>
    private val voices: Map<String, VoicePack>

    init {
        NativeRuntime.loadOnnxRuntime(context)
        env = OrtEnvironment.getEnvironment()

        val dir = ensureAssets()
        val options = OrtSession.SessionOptions().also {
            it.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        encoder = env.createSession(File(dir, "kokoro_pred_encoder.onnx").absolutePath, options)
        prosody = env.createSession(File(dir, "kokoro_pred_prosody.onnx").absolutePath, options)
        har = env.createSession(File(dir, "kokoro_har.onnx").absolutePath, options)

        val config = JSONObject(File(dir, "config.json").readText())
        val vocabJson = config.getJSONObject("vocab")
        vocab = vocabJson.keys().asSequence().associate { key ->
            key.codePointAt(0) to vocabJson.getInt(key)
        }

        voices = TtsVoice.kokoroVoices.associateWith { loadVoicePack(dir, it) }
    }

    private fun loadVoicePack(dir: File, name: String): VoicePack {
        val meta = JSONObject(File(dir, "voice_$name.json").readText())
        val shape = meta.getJSONArray("shape")
        val rows = shape.getInt(0)
        val voiceChannels = shape.getInt(1)
        val dim = shape.getInt(2)
        require(voiceChannels == 1 && dim == 256) { "unexpected voice shape: $meta" }
        val voice = readFloatAsset(File(dir, "voice_$name.f32"))
        require(voice.size == rows * dim) { "bad voice size for $name: ${voice.size}" }
        return VoicePack(rows, dim, voice)
    }

    fun prepare(phonemes: String, voiceName: String): PreparedChain {
        val ids = idsFromIpa(phonemes)
        require(ids.size >= 2) { "phonemizer produced no known Kokoro symbols: $phonemes" }
        val kokoroVoice = TtsVoice.kokoroVoice(voiceName)
        val style = styleForTokenCount(ids.size, kokoroVoice)
        val styleDec = style.copyOfRange(0, 128)
        val stylePred = style.copyOfRange(128, 256)

        val encoded = runEncoder(ids, stylePred)
        val fitted = fitToBucket(encoded, stylePred)
        val harSource = runHar(fitted.f0)

        val dir = File(context.cacheDir, "kokoro-chain-${System.nanoTime()}").also { it.mkdirs() }
        writeFloats(File(dir, "input_0.bin"), fitted.asr)
        writeFloats(File(dir, "input_1.bin"), fitted.f0)
        writeFloats(File(dir, "input_2.bin"), fitted.noise)
        writeFloats(File(dir, "input_3.bin"), styleDec)
        writeFloats(File(dir, "input_4.bin"), harSource)
        Log.i(TAG, "prepared voice=$kokoroVoice phonemes=${phonemes.length} ids=${ids.size} bucket=f${fitted.bucket}")
        return PreparedChain(fitted.bucket, dir)
    }

    override fun close() {
        encoder.close()
        prosody.close()
        har.close()
    }

    private fun idsFromIpa(ipa: String): LongArray {
        val ids = ArrayList<Long>()
        ids.add(0L)
        val missing = LinkedHashSet<String>()
        var index = 0
        while (index < ipa.length) {
            val cp = ipa.codePointAt(index)
            val id = vocab[cp]
            if (id != null) {
                ids.add(id.toLong())
            } else if (!Character.isWhitespace(cp)) {
                missing.add(String(Character.toChars(cp)))
            }
            index += Character.charCount(cp)
        }
        ids.add(0L)
        if (missing.isNotEmpty()) Log.w(TAG, "dropping IPA chars not in Kokoro vocab: $missing")
        return ids.toLongArray()
    }

    private fun styleForTokenCount(tokenCount: Int, voiceName: String): FloatArray {
        val pack = voices[voiceName] ?: error("Kokoro voice missing: $voiceName")
        val row = (tokenCount - 1).coerceIn(0, pack.rows - 1)
        return pack.values.copyOfRange(row * pack.dim, row * pack.dim + pack.dim)
    }

    private fun runEncoder(ids: LongArray, stylePred: FloatArray): Encoded {
        tensor(ids, longArrayOf(1, ids.size.toLong())).use { idTensor ->
            tensor(stylePred, longArrayOf(1, 128)).use { styleTensor ->
                encoder.run(mapOf("input_ids" to idTensor, "style_p" to styleTensor)).use { result ->
                    val d = result.floatOutput(0)
                    val tEn = result.floatOutput(1)
                    val dur = result.floatOutput(2)
                    return Encoded(ids.size, d, tEn, dur)
                }
            }
        }
    }

    private fun fitToBucket(encoded: Encoded, stylePred: FloatArray): Fitted {
        val baseIndices = durationIndices(encoded.dur, 1.0f)
        val baseT = baseIndices.size
        if (baseT > (BUCKETS.last() * 1.15f).toInt()) {
            throw BucketOverflowException("utterance too long for current Kokoro G5 buckets ($baseT frames)")
        }

        val bucket = BUCKETS.minBy { abs(ln(baseT.toDouble() / it.toDouble())) }
        var speed = baseT.toFloat() / bucket.toFloat()
        val speedShift = maxOf(speed, 1.0f / speed)
        if (encoded.tokenCount >= MIN_SPLIT_TOKEN_COUNT && speedShift > MAX_BUCKET_SPEED_SHIFT) {
            throw BucketOverflowException(
                "bucket f$bucket would require ${"%.2f".format(speedShift)}x tempo shift for $baseT frames"
            )
        }
        var indices = baseIndices
        repeat(4) {
            indices = durationIndices(encoded.dur, speed)
            val t = indices.size
            if (abs(t - bucket) <= SLACK) return@repeat
            speed *= t.toFloat() / bucket.toFloat()
        }

        val t = indices.size
        val asrRaw = gatherTEn(encoded.tEn, encoded.tokenCount, indices)
        val enRaw = gatherD(encoded.d, encoded.tokenCount, indices)
        val (f0Raw, noiseRaw) = runProsody(enRaw, t, stylePred)

        val asr = FloatArray(512 * bucket)
        val f0 = FloatArray(2 * bucket)
        val noise = FloatArray(2 * bucket)
        val copyFrames = minOf(t, bucket)
        for (c in 0 until 512) {
            System.arraycopy(asrRaw, c * t, asr, c * bucket, copyFrames)
        }
        System.arraycopy(f0Raw, 0, f0, 0, minOf(f0Raw.size, f0.size))
        System.arraycopy(noiseRaw, 0, noise, 0, minOf(noiseRaw.size, noise.size))

        Log.i(TAG, "fit $baseT frames -> f$bucket speed=${"%.3f".format(speed)} final=$t")
        return Fitted(bucket, asr, f0, noise)
    }

    private fun durationIndices(dur: FloatArray, speed: Float): IntArray {
        val out = ArrayList<Int>()
        for (i in dur.indices) {
            val count = (dur[i] / speed).roundToInt().coerceAtLeast(1)
            repeat(count) { out.add(i) }
        }
        return out.toIntArray()
    }

    private fun gatherTEn(tEn: FloatArray, tokenCount: Int, indices: IntArray): FloatArray {
        val out = FloatArray(512 * indices.size)
        for (c in 0 until 512) {
            val srcBase = c * tokenCount
            val dstBase = c * indices.size
            for (j in indices.indices) out[dstBase + j] = tEn[srcBase + indices[j]]
        }
        return out
    }

    private fun gatherD(d: FloatArray, tokenCount: Int, indices: IntArray): FloatArray {
        val out = FloatArray(640 * indices.size)
        for (k in 0 until 640) {
            val dstBase = k * indices.size
            for (j in indices.indices) out[dstBase + j] = d[indices[j] * 640 + k]
        }
        require(d.size == tokenCount * 640) { "unexpected encoder d size: ${d.size}" }
        return out
    }

    private fun runProsody(en: FloatArray, frames: Int, stylePred: FloatArray): Pair<FloatArray, FloatArray> {
        tensor(en, longArrayOf(1, 640, frames.toLong())).use { enTensor ->
            tensor(stylePred, longArrayOf(1, 128)).use { styleTensor ->
                prosody.run(mapOf("en" to enTensor, "style_p" to styleTensor)).use { result ->
                    return result.floatOutput(0) to result.floatOutput(1)
                }
            }
        }
    }

    private fun runHar(f0: FloatArray): FloatArray {
        tensor(f0, longArrayOf(1, f0.size.toLong())).use { f0Tensor ->
            har.run(mapOf("f0" to f0Tensor)).use { result ->
                return result.floatOutput(0)
            }
        }
    }

    private fun tensor(values: FloatArray, shape: LongArray): OnnxTensor {
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(values), shape)
    }

    private fun tensor(values: LongArray, shape: LongArray): OnnxTensor {
        return OnnxTensor.createTensor(env, LongBuffer.wrap(values), shape)
    }

    private fun OrtSession.Result.floatOutput(index: Int): FloatArray {
        return flattenFloats(get(index).value)
    }

    private fun flattenFloats(value: Any?): FloatArray {
        val out = ArrayList<Float>()
        fun walk(v: Any?) {
            when (v) {
                null -> Unit
                is FloatArray -> out.addAll(v.asIterable())
                is DoubleArray -> v.forEach { out.add(it.toFloat()) }
                is Number -> out.add(v.toFloat())
                is Array<*> -> v.forEach { walk(it) }
                else -> error("unexpected ONNX output type: ${v.javaClass.name}")
            }
        }
        walk(value)
        return out.toFloatArray()
    }

    private fun ensureAssets(): File {
        val dir = File(context.filesDir, "kokoro-onnx")
        if (requiredAssets().all { File(dir, it).isFile }) return dir
        if (dir.exists()) dir.deleteRecursively()
        dir.mkdirs()
        copyAssetDir("kokoro", dir)
        return dir
    }

    private fun requiredAssets(): List<String> {
        return listOf(
            "config.json",
            "kokoro_pred_encoder.onnx",
            "kokoro_pred_prosody.onnx",
            "kokoro_har.onnx",
        ) + TtsVoice.kokoroVoices.flatMap { listOf("voice_$it.json", "voice_$it.f32") }
    }

    private fun copyAssetDir(assetPath: String, target: File) {
        val children = context.assets.list(assetPath)?.toList().orEmpty()
        if (children.isEmpty()) {
            target.parentFile?.mkdirs()
            context.assets.open(assetPath).use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
            return
        }
        target.mkdirs()
        for (child in children) copyAssetDir("$assetPath/$child", File(target, child))
    }

    private fun readFloatAsset(file: File): FloatArray {
        val bytes = file.readBytes()
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    private fun writeFloats(file: File, values: FloatArray) {
        val buffer = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in values) buffer.putFloat(v)
        file.writeBytes(buffer.array())
    }

    data class PreparedChain(val bucket: Int, val inputDir: File)

    private data class Encoded(
        val tokenCount: Int,
        val d: FloatArray,
        val tEn: FloatArray,
        val dur: FloatArray,
    )

    private data class Fitted(
        val bucket: Int,
        val asr: FloatArray,
        val f0: FloatArray,
        val noise: FloatArray,
    )

    private data class VoicePack(
        val rows: Int,
        val dim: Int,
        val values: FloatArray,
    )

    companion object {
        private const val TAG = "KokoroOnnxFrontend"
        private val BUCKETS = intArrayOf(20, 60, 100)
        private const val SLACK = 2
        private const val MAX_BUCKET_SPEED_SHIFT = 1.30f
        private const val MIN_SPLIT_TOKEN_COUNT = 12
    }
}
