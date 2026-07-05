package com.termux.udttsr

import android.content.Context
import android.util.Log
import java.io.File
import java.util.Locale
import java.util.concurrent.TimeUnit

class EspeakPhonemizer(private val context: Context) {
    fun phonemize(text: String, voice: String): String {
        val lang = when (voice) {
            TtsVoice.DE -> "de"
            else -> "en-us"
        }
        val normalized = normalizeText(text)
        if (normalized.isBlank()) return ""
        ensureData()

        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        val binary = File(nativeLibDir, "libespeak_ng_bin.so")
        val pb = ProcessBuilder(
            binary.absolutePath,
            "-q",
            "--ipa=3",
            "-v",
            lang,
            normalized,
        )
        pb.environment()["LD_LIBRARY_PATH"] = "$nativeLibDir:/vendor/lib64"
        pb.environment()["ESPEAK_DATA_PATH"] = dataDir().absolutePath
        pb.redirectErrorStream(true)

        val proc = pb.start()
        val output = proc.inputStream.bufferedReader().readText()
        if (!proc.waitFor(TIMEOUT_MS, TimeUnit.MILLISECONDS)) {
            proc.destroyForcibly()
            error("espeak-ng timed out")
        }
        if (proc.exitValue() != 0) {
            error("espeak-ng failed exit=${proc.exitValue()} output=$output")
        }
        val phonemes = postprocess(output.trim(), voice)
        Log.i(TAG, "phonemized lang=$lang chars=${text.length} phonemes=${phonemes.length}")
        return phonemes
    }

    private fun ensureData() {
        val dir = dataDir()
        val marker = File(dir, ".udttsr-ready")
        if (marker.exists()) return
        if (dir.exists()) dir.deleteRecursively()
        dir.mkdirs()
        copyAssetDir("espeak-ng-data", dir)
        marker.writeText("ok\n")
    }

    private fun dataDir(): File = File(context.filesDir, "espeak-ng-data")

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
        for (child in children) {
            copyAssetDir("$assetPath/$child", File(target, child))
        }
    }

    private fun normalizeText(input: String): String {
        return input
            .replace('‘', '\'')
            .replace('’', '\'')
            .replace('«', '“')
            .replace('»', '”')
            .replace('“', '"')
            .replace('”', '"')
            .replace('(', '«')
            .replace(')', '»')
            .replace("、", ", ")
            .replace("。", ". ")
            .replace("！", "! ")
            .replace("，", ", ")
            .replace("：", ": ")
            .replace("；", "; ")
            .replace("？", "? ")
            .replace(Regex("[^\\S \\n]"), " ")
            .replace(Regex("  +"), " ")
            .replace(Regex("\\bD[Rr]\\.(?= [A-Z])"), "Doctor")
            .replace(Regex("\\b(?:Mr\\.|MR\\.(?= [A-Z]))"), "Mister")
            .replace(Regex("\\b(?:Ms\\.|MS\\.(?= [A-Z]))"), "Miss")
            .replace(Regex("\\b(?:Mrs\\.|MRS\\.(?= [A-Z]))"), "Mrs")
            .replace(Regex("\\betc\\.(?! [A-Z])", RegexOption.IGNORE_CASE), "etc")
            .trim()
    }

    private fun postprocess(raw: String, voice: String): String {
        var s = raw
            .replace("\u200d", "")
            .replace("kəkˈoːɹoʊ", "kˈoʊkəɹoʊ")
            .replace("kəkˈɔːɹəʊ", "kˈəʊkəɹəʊ")
            .replace("ʲ", "j")
            .replace("r", "ɹ")
            .replace("x", "k")
            .replace("ɬ", "l")
            .replace(Regex("(?<=[a-zɹː])(?=hˈʌndɹɪd)"), " ")
            .replace(Regex(" z(?=[;:,.!?¡¿—…\"«»“” ]|$)"), "z")

        if (voice != TtsVoice.DE) {
            s = s.replace(Regex("(?<=nˈaɪn)ti(?!ː)"), "di")
        } else {
            s = s
                .replace("ʏ", "ɪ")
                .replace("ɔʏ", "ɔɪ")
        }
        return s.trim()
    }

    companion object {
        private const val TAG = "EspeakPhonemizer"
        private const val TIMEOUT_MS = 5_000L
    }
}
