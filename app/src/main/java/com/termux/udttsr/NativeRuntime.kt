package com.termux.udttsr

import android.content.Context
import java.io.File

object NativeRuntime {
    private const val SYSTEM_BIN_DIR = "/system/bin/udttsr"
    private const val SYSTEM_LIB_DIR = "/system/lib64/udttsr"
    private const val SYSTEM_DISPATCH_DIR = "/system/lib64/agora"
    private const val TMP_BIN_DIR = "/data/local/tmp/udttsr/bin"
    private const val TMP_LIB_DIR = "/data/local/tmp/udttsr/lib64"
    private const val TMP_DISPATCH_DIR = "/data/local/tmp/agora"
    private const val DISPATCH_LIB = "libLiteRtDispatch_GoogleTensor.so"
    private const val SOUTHBOUND_LIB = "libedgetpu_litert.so"

    fun executable(context: Context, name: String): File {
        return executableCandidates(context, name).firstOrNull { it.canExecute() }
            ?: error("native executable missing or not executable: $name in ${executableCandidates(context, name).joinToString { it.absolutePath }}")
    }

    fun libraryPath(context: Context): String {
        return libraryDirs(context)
            .filter { it.isDirectory }
            .joinToString(separator = ":") { it.absolutePath }
    }

    fun dispatchDir(context: Context): String {
        return dispatchDirs(context).firstOrNull { dispatchDirReady(it) }?.absolutePath
            ?: error("complete NPU dispatch runtime missing: $DISPATCH_LIB + $SOUTHBOUND_LIB")
    }

    fun workerLibraryPath(context: Context): String {
        return (listOf(File(dispatchDir(context))) + libraryDirs(context))
            .filter { it.isDirectory }
            .distinctBy { it.absolutePath }
            .joinToString(separator = ":") { it.absolutePath }
    }

    fun loadOnnxRuntime(context: Context) {
        val dir = File(context.applicationInfo.nativeLibraryDir)
        if (!File(dir, "libonnxruntime.so").isFile || !File(dir, "libonnxruntime4j_jni.so").isFile) return

        System.load(File(dir, "libonnxruntime.so").absolutePath)
        System.load(File(dir, "libonnxruntime4j_jni.so").absolutePath)
    }

    private fun executableCandidates(context: Context, name: String): List<File> {
        val nativeLibDir = File(context.applicationInfo.nativeLibraryDir)
        return listOf(
            File(nativeLibDir, name),
            File(TMP_BIN_DIR, name),
            File(SYSTEM_BIN_DIR, name),
        )
    }

    private fun libraryDirs(context: Context): List<File> {
        return listOf(
            File(context.applicationInfo.nativeLibraryDir),
            File(TMP_LIB_DIR),
            File(SYSTEM_LIB_DIR),
        )
    }

    private fun dispatchDirs(context: Context): List<File> {
        return listOf(
            File(context.applicationInfo.nativeLibraryDir),
            File(TMP_DISPATCH_DIR),
            File(SYSTEM_DISPATCH_DIR),
            File(TMP_LIB_DIR),
            File(SYSTEM_LIB_DIR),
        )
    }

    private fun dispatchDirReady(dir: File): Boolean {
        return File(dir, DISPATCH_LIB).isFile && File(dir, SOUTHBOUND_LIB).isFile
    }
}
