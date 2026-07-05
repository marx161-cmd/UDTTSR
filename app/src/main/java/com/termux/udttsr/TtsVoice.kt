package com.termux.udttsr

import java.util.Locale

object TtsVoice {
    const val EN = "udttsr-en-af-heart"
    const val DE = "udttsr-de-af-heart"

    fun isKnown(name: String?): Boolean = name == EN || name == DE

    fun defaultForLanguage(language: String?): String {
        return if (language == Locale.GERMAN.isO3Language || language == Locale.GERMAN.language) DE else EN
    }
}
