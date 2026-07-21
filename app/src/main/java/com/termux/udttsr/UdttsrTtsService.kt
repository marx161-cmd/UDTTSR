package com.termux.udttsr

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import android.util.Log
import java.util.Locale

class UdttsrTtsService : TextToSpeechService() {
    private var stopped = false
    private val worker by lazy { KokoroWorkerClient(this) }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        return when (normalizeLang(lang)) {
            "en" -> TextToSpeech.LANG_AVAILABLE
            "de" -> TextToSpeech.LANG_AVAILABLE
            else -> TextToSpeech.LANG_NOT_SUPPORTED
        }
    }

    override fun onGetLanguage(): Array<String> {
        return arrayOf(Locale.ENGLISH.isO3Language, Locale.US.isO3Country, "")
    }

    override fun onGetVoices(): MutableList<Voice> {
        val features = emptySet<String>()
        return TtsVoice.all.mapTo(mutableListOf()) { entry ->
            Voice(entry.name, entry.locale, Voice.QUALITY_NORMAL, Voice.LATENCY_LOW, false, features)
        }
    }

    override fun onIsValidVoiceName(voiceName: String?): Int {
        return if (TtsVoice.isKnown(voiceName)) TextToSpeech.SUCCESS else TextToSpeech.ERROR
    }

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String? {
        if (onIsLanguageAvailable(lang, country, variant) < TextToSpeech.LANG_AVAILABLE) return null
        return if (normalizeLang(lang) == "de") TtsVoice.DE else TtsVoice.EN
    }

    override fun onLoadVoice(voiceName: String?): Int = onIsValidVoiceName(voiceName)

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        return onIsLanguageAvailable(lang, country, variant)
    }

    override fun onStop() {
        stopped = true
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback) {
        stopped = false
        val text = request?.charSequenceText?.toString()?.trim().orEmpty()
        val voice = requestedVoice(request)
        val chunks = TextChunker.split(text)
        Log.i(TAG, "synthesize voice=$voice chars=${text.length} chunks=${chunks.size}")

        if (callback.start(SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1) != TextToSpeech.SUCCESS) {
            callback.error(TextToSpeech.ERROR_SYNTHESIS)
            return
        }

        try {
            for ((index, chunk) in chunks.withIndex()) {
                if (stopped) break
                val started = System.currentTimeMillis()
                val pcm = worker.synthesize(chunk, voice)
                if (!writePcm(callback, pcm)) return
                if (index != chunks.lastIndex && !writePcm(callback, KokoroWorkerClient.silencePcm(CHUNK_GAP_MS))) return
                Log.i(TAG, "chunk ${index + 1}/${chunks.size} pcm_ms=${pcm.size / 2 * 1000 / SAMPLE_RATE} elapsed_ms=${System.currentTimeMillis() - started}")
            }
            if (stopped) callback.error(TextToSpeech.STOPPED) else callback.done()
        } catch (e: Exception) {
            Log.e(TAG, "synthesis failed", e)
            callback.error(TextToSpeech.ERROR_SYNTHESIS)
        }
    }

    private fun requestedVoice(request: SynthesisRequest?): String {
        request?.voiceName?.takeIf { TtsVoice.isKnown(it) }?.let { return it }
        return TtsVoice.defaultForLanguage(request?.language)
    }

    private fun normalizeLang(lang: String?): String? {
        return when (lang?.lowercase(Locale.US)) {
            Locale.ENGLISH.language, Locale.ENGLISH.isO3Language -> "en"
            Locale.GERMAN.language, Locale.GERMAN.isO3Language, "ger" -> "de"
            else -> lang
        }
    }

    private fun writePcm(callback: SynthesisCallback, pcm: ByteArray): Boolean {
        var offset = 0
        val max = callback.maxBufferSize.coerceAtMost(MAX_CALLBACK_CHUNK_BYTES).coerceAtLeast(512)
        while (!stopped && offset < pcm.size) {
            val count = minOf(max, pcm.size - offset)
            if (callback.audioAvailable(pcm, offset, count) != TextToSpeech.SUCCESS) {
                callback.error(TextToSpeech.ERROR_OUTPUT)
                return false
            }
            offset += count
        }
        return !stopped
    }

    companion object {
        private const val TAG = "UDTTSR"
        private const val SAMPLE_RATE = 24_000
        private const val MAX_CALLBACK_CHUNK_BYTES = 4096
        private const val CHUNK_GAP_MS = 120
    }
}
