#include <stdint.h>
#include <stdlib.h>

enum audio_object_format {
    AUDIO_OBJECT_FORMAT_S8,
};

struct audio_object {
    int unused;
};

int audio_object_open(struct audio_object *object, enum audio_object_format format,
                      uint32_t rate, uint8_t channels) {
    (void)object;
    (void)format;
    (void)rate;
    (void)channels;
    return 0;
}

void audio_object_close(struct audio_object *object) {
    (void)object;
}

void audio_object_destroy(struct audio_object *object) {
    free(object);
}

int audio_object_write(struct audio_object *object, const void *data, size_t bytes) {
    (void)object;
    (void)data;
    return (int)bytes;
}

int audio_object_drain(struct audio_object *object) {
    (void)object;
    return 0;
}

int audio_object_flush(struct audio_object *object) {
    (void)object;
    return 0;
}

const char *audio_object_strerror(struct audio_object *object, int error) {
    (void)object;
    (void)error;
    return "pcaudio stub";
}

struct audio_object *create_audio_device_object(const char *device,
                                                const char *application_name,
                                                const char *description) {
    (void)device;
    (void)application_name;
    (void)description;
    return (struct audio_object *)calloc(1, sizeof(struct audio_object));
}
