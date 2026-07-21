package com.termux.udttsr

import java.util.Locale

object TtsVoice {
    const val EN = "udttsr-en-af-heart"
    const val EN_ALLOY = "udttsr-en-af-alloy"
    const val DE = "udttsr-de-af-heart"
    const val DE_ALLOY = "udttsr-de-af-alloy"

    val all = listOf(
        Entry(EN, Locale.US, "af_heart"),
        Entry(EN_ALLOY, Locale.US, "af_alloy"),
        Entry(DE, Locale.GERMANY, "af_heart"),
        Entry(DE_ALLOY, Locale.GERMANY, "af_alloy"),
    )

    val kokoroVoices = all.map { it.kokoroVoice }.distinct()

    fun isKnown(name: String?): Boolean = all.any { it.name == name }

    fun entry(name: String?): Entry? = all.firstOrNull { it.name == name }

    fun kokoroVoice(name: String?): String = entry(name)?.kokoroVoice ?: "af_heart"

    fun isGerman(name: String?): Boolean = entry(name)?.locale?.language == Locale.GERMAN.language

    fun defaultForLanguage(language: String?): String {
        return if (language == Locale.GERMAN.isO3Language || language == Locale.GERMAN.language) DE else EN
    }

    data class Entry(
        val name: String,
        val locale: Locale,
        val kokoroVoice: String,
    )
}
