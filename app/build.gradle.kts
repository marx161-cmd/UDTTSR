plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.termux.udttsr"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.termux.udttsr"
        minSdk = 33
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
    }

    signingConfigs {
        create("termux") {
            val keystore = project.findProperty("TERMUX_KEYSTORE") as String?
            if (!keystore.isNullOrBlank()) {
                storeFile = file(keystore)
                storePassword = project.findProperty("TERMUX_STORE_PASSWORD") as String?
                keyAlias = project.findProperty("TERMUX_KEY_ALIAS") as String?
                keyPassword = project.findProperty("TERMUX_KEY_PASSWORD") as String?
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (project.findProperty("TERMUX_KEYSTORE") != null) {
                signingConfig = signingConfigs.getByName("termux")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            // false = store .so uncompressed + page-aligned (extractNativeLibs=false).
            // Required for crDroid presigned-prebuilt check (compressed JNI libs are
            // rejected by check_prebuilt_presigned_apk.py). Was true → broke OTA build.
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.27.0")
}
