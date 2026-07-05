package com.termux.udttsr

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.widget.Toast

class ShareReadActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val text = extractText(intent)
        if (text.isNullOrBlank()) {
            Toast.makeText(this, "UDTTSR: nothing to read", Toast.LENGTH_SHORT).show()
        } else {
            ReadAloudService.start(this, text)
            Toast.makeText(this, "UDTTSR: reading…", Toast.LENGTH_SHORT).show()
        }
        finish()
    }

    private fun extractText(intent: Intent?): String? {
        return when (intent?.action) {
            Intent.ACTION_PROCESS_TEXT -> intent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString()
            Intent.ACTION_SEND -> intent.getStringExtra(Intent.EXTRA_TEXT)
            else -> null
        }
    }
}
