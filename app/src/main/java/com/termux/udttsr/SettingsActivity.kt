package com.termux.udttsr

import android.app.Activity
import android.os.Bundle
import android.widget.TextView

class SettingsActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(TextView(this).apply {
            text = "UDTTSR Kokoro G5\n\nAvailable style packs: af_heart and af_alloy. The NPU graphs are shared; only the Kokoro style vector changes."
            textSize = 18f
            setPadding(32, 32, 32, 32)
        })
    }
}
