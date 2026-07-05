package com.termux.udttsr

import android.app.Activity
import android.os.Bundle
import android.widget.TextView

class SettingsActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(TextView(this).apply {
            text = "UDTTSR Kokoro G5\n\nEnglish and German expose the same af_heart voice while the native worker is being wired."
            textSize = 18f
            setPadding(32, 32, 32, 32)
        })
    }
}
