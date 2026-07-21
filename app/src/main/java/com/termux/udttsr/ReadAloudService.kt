package com.termux.udttsr

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.IBinder
import android.util.Log

class ReadAloudService : Service() {
    private val worker by lazy { KokoroWorkerClient(this) }

    @Volatile
    private var stopped = false
    private var playThread: Thread? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopReading()
            return START_NOT_STICKY
        }

        val text = intent?.getStringExtra(EXTRA_TEXT).orEmpty()
        startForeground(NOTIFICATION_ID, buildNotification())
        stopped = false
        playThread?.interrupt()
        playThread = Thread { playText(text) }.also {
            it.name = "UDTTSR-ReadAloud"
            it.isDaemon = true
            it.start()
        }
        return START_NOT_STICKY
    }

    private fun playText(text: String) {
        val chunks = TextChunker.split(text)
        val minBuf = AudioTrack.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(SAMPLE_RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(minBuf * 4)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        track.play()
        try {
            for ((index, chunk) in chunks.withIndex()) {
                if (stopped) break
                val pcm = try {
                    worker.synthesize(chunk, TtsVoice.EN)
                } catch (e: Exception) {
                    Log.e(TAG, "read-aloud chunk failed: \"$chunk\"", e)
                    continue
                }
                var offset = 0
                while (!stopped && offset < pcm.size) {
                    val written = track.write(pcm, offset, pcm.size - offset)
                    if (written <= 0) break
                    offset += written
                }
                if (!stopped && index != chunks.lastIndex) {
                    val gap = KokoroWorkerClient.silencePcm(CHUNK_GAP_MS)
                    track.write(gap, 0, gap.size)
                }
            }
        } finally {
            track.stop()
            track.release()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
    }

    private fun stopReading() {
        stopped = true
        playThread?.interrupt()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        stopped = true
        playThread?.interrupt()
        super.onDestroy()
    }

    private fun buildNotification(): Notification {
        val channelId = ensureChannel()
        val stopIntent = Intent(this, ReadAloudService::class.java).setAction(ACTION_STOP)
        val stopPending = PendingIntent.getService(
            this, 0, stopIntent, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return Notification.Builder(this, channelId)
            .setContentTitle("UDTTSR")
            .setContentText("Reading…")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .addAction(0, "Stop", stopPending)
            .setOngoing(true)
            .build()
    }

    private fun ensureChannel(): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java)
            if (nm.getNotificationChannel(CHANNEL_ID) == null) {
                nm.createNotificationChannel(
                    NotificationChannel(CHANNEL_ID, "Read aloud", NotificationManager.IMPORTANCE_LOW)
                )
            }
        }
        return CHANNEL_ID
    }

    companion object {
        private const val TAG = "UDTTSR-ReadAloud"
        private const val CHANNEL_ID = "udttsr-read-aloud"
        private const val NOTIFICATION_ID = 42
        private const val SAMPLE_RATE = 24_000
        private const val CHUNK_GAP_MS = 120
        private const val EXTRA_TEXT = "text"
        const val ACTION_STOP = "com.termux.udttsr.READ_ALOUD_STOP"

        fun start(context: Context, text: String) {
            val intent = Intent(context, ReadAloudService::class.java).putExtra(EXTRA_TEXT, text)
            context.startForegroundService(intent)
        }
    }
}
