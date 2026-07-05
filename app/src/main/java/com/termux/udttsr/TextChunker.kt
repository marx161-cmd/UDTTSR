package com.termux.udttsr

object TextChunker {
    private const val MAX_CHARS = 180

    fun split(text: String): List<String> {
        val normalized = text.replace(Regex("\\s+"), " ").trim()
        if (normalized.isEmpty()) return emptyList()

        val out = ArrayList<String>()
        val sentencePattern = Regex("([^.!?;:]+[.!?;:]?)")
        for (match in sentencePattern.findAll(normalized)) {
            addBounded(out, match.value.trim())
        }
        if (out.isEmpty()) addBounded(out, normalized)
        return out
    }

    private fun addBounded(out: MutableList<String>, text: String) {
        var rest = text.trim()
        while (rest.length > MAX_CHARS) {
            val split = rest.lastIndexOf(' ', MAX_CHARS).takeIf { it > 32 } ?: MAX_CHARS
            out += rest.substring(0, split).trim()
            rest = rest.substring(split).trim()
        }
        if (rest.isNotEmpty()) out += rest
    }
}
