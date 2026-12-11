import java.io.ByteArrayOutputStream
import javax.inject.Inject
import org.gradle.api.DefaultTask
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.androidApplication)
    alias(libs.plugins.composeCompiler)
}

kotlin {
    compilerOptions {
        jvmTarget = JvmTarget.JVM_11
    }
}

dependencies {
    implementation(project(":shared"))

    implementation(libs.androidx.activity.compose)

    implementation(libs.compose.uiToolingPreview)
    debugImplementation(libs.compose.uiTooling)
}

android {
    namespace = "com.rng.crossdeviceaifeedback"
    compileSdk = libs.versions.android.compileSdk.get().toInt()

    defaultConfig {
        applicationId = "com.rng.crossdeviceaifeedback"
        minSdk = libs.versions.android.minSdk.get().toInt()
        targetSdk = libs.versions.android.targetSdk.get().toInt()
        versionCode = 1
        versionName = "1.0"
    }
    androidResources {
        noCompress += "tflite"
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        compose = true
    }
}

abstract class EB1SummaryTask : DefaultTask() {
    @get:Inject
    abstract val execOperations: ExecOperations

    @get:InputFile
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val agentScript: RegularFileProperty

    @get:Internal
    abstract val rootDirProperty: DirectoryProperty

    @TaskAction
    fun generate() {
        val script = agentScript.get().asFile
        if (!script.exists()) {
            println("EB-1 Agent Script not found at ${script.absolutePath}")
            return
        }
        val rootDir = rootDirProperty.get().asFile
        val output = ByteArrayOutputStream()
        val execResult = execOperations.exec {
            workingDir(rootDir)
            val currentPath = System.getenv("PATH") ?: ""
            environment("PATH", "/usr/bin:/bin:/opt/homebrew/bin:$currentPath")
            commandLine(
                "sh",
                "-c",
                "/usr/bin/git log --oneline -n 10 | python3 ${script.absolutePath} --prompt \"Summarize these Android Studio commits into a single paragraph highlighting edge inference improvements and architectural changes.\""
            )
            standardOutput = output
            isIgnoreExitValue = true
        }
        if (execResult.exitValue == 0) {
            val result = output.toString().trim()
            if (result.isNotEmpty()) {
                println("\n=== EB-1 AUTOMATED RESEARCH LOG ===")
                println(result)
                println("===================================\n")
            }
        }
    }
}

tasks.register<EB1SummaryTask>("generateEB1Summary") {
    group = "EB-1 Tracker"
    description = "Generates an EB-1 progress summary using the local antigravity agent."
    agentScript.set(layout.projectDirectory.file("../scripts/antigravity_agent.py"))
    rootDirProperty.set(layout.projectDirectory.dir(".."))
}

tasks.matching { it.name == "assembleDebug" }.configureEach {
    finalizedBy("generateEB1Summary")
}
