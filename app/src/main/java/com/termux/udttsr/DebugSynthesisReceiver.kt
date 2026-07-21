package com.termux.udttsr

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class DebugSynthesisReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val pending = goAsync()
        Thread {
            try {
                val text = intent.getStringExtra("text") ?: "Hello world."
                val voice = intent.getStringExtra("voice")?.takeIf { TtsVoice.isKnown(it) } ?: TtsVoice.EN
                val started = System.currentTimeMillis()
                val worker = KokoroWorkerClient(context.applicationContext)
                val chunks = TextChunker.split(text)
                val outPcm = ByteArrayOutputStream()
                for ((index, chunk) in chunks.withIndex()) {
                    outPcm.write(worker.synthesize(chunk, voice))
                    if (index != chunks.lastIndex) outPcm.write(KokoroWorkerClient.silencePcm(CHUNK_GAP_MS))
                }
                val pcm = outPcm.toByteArray()
                val outDir = context.getExternalFilesDir(null) ?: context.filesDir
                val out = File(outDir, "debug-kokoro.wav")
                writeWav(out, pcm)
                Log.i(TAG, "debug synth ok chunks=${chunks.size} bytes=${pcm.size} ms=${System.currentTimeMillis() - started} out=${out.absolutePath}")
            } catch (e: Exception) {
                Log.e(TAG, "debug synth failed", e)
            } finally {
                pending.finish()
            }
        }.also {
            it.name = "UDTTSR-debug-synth"
            it.start()
        }
    }

    private fun writeWav(file: File, pcm: ByteArray) {
        file.parentFile?.mkdirs()
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + pcm.size)
        header.put("WAVEfmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1)
        header.putShort(1)
        header.putInt(SAMPLE_RATE)
        header.putInt(SAMPLE_RATE * 2)
        header.putShort(2)
        header.putShort(16)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(pcm.size)
        file.outputStream().use { output ->
            output.write(header.array())
            output.write(pcm)
        }
    }

    companion object {
        const val ACTION = "com.termux.udttsr.DEBUG_SYNTH"
        private const val TAG = "UDTTSR-DebugSynth"
        private const val SAMPLE_RATE = 24_000
        private const val CHUNK_GAP_MS = 120
    }
}
