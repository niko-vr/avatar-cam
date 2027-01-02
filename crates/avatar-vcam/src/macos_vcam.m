// Writer for the OBS Virtual Camera sink stream on macOS 13+.
//
// OBS Studio installs a CoreMediaIO camera extension. Apps such as Zoom read
// the source stream. A producer writes frames into the sink stream, the same
// way the OBS virtual-camera output does. OBS itself does not need to stay open.

#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreMediaIO/CMIOHardware.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <stdlib.h>
#import <string.h>

// Official OBS Studio camera-extension device UUID (CMakePresets.json).
static NSString *const kObsDeviceUUID = @"7626645E-4425-469E-9D8B-97E0FA59AC75";

typedef struct AvatarVcam {
    CMIODeviceID device;
    CMIOStreamID stream;
    CMSimpleQueueRef queue;
    CMFormatDescriptionRef format;
    CVPixelBufferPoolRef pool;
    uint32_t width;
    uint32_t height;
    uint32_t frames;
    int started;
} AvatarVcam;

static void set_err(char *err, size_t err_len, NSString *message) {
    if (!err || err_len == 0) {
        return;
    }
    const char *utf8 = message.UTF8String ?: "virtual camera error";
    strncpy(err, utf8, err_len - 1);
    err[err_len - 1] = 0;
}

static OSStatus copy_devices(CMIOObjectID **devices, UInt32 *count) {
    CMIOObjectPropertyAddress address = {
        kCMIOHardwarePropertyDevices,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain,
    };
    UInt32 size = 0;
    OSStatus status = CMIOObjectGetPropertyDataSize(kCMIOObjectSystemObject, &address, 0, NULL, &size);
    if (status != noErr) {
        return status;
    }
    *count = size / sizeof(CMIOObjectID);
    *devices = calloc(*count, sizeof(CMIOObjectID));
    if (!*devices) {
        return -1;
    }
    UInt32 used = 0;
    status = CMIOObjectGetPropertyData(kCMIOObjectSystemObject, &address, 0, NULL, size, &used, *devices);
    if (status != noErr) {
        free(*devices);
        *devices = NULL;
        *count = 0;
    }
    return status;
}

static NSString *device_uid(CMIOObjectID device) {
    CMIOObjectPropertyAddress address = {
        kCMIODevicePropertyDeviceUID,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain,
    };
    UInt32 size = 0;
    if (CMIOObjectGetPropertyDataSize(device, &address, 0, NULL, &size) != noErr || size == 0) {
        return nil;
    }
    CFStringRef uid = NULL;
    UInt32 used = 0;
    if (CMIOObjectGetPropertyData(device, &address, 0, NULL, size, &used, &uid) != noErr || !uid) {
        return nil;
    }
    NSString *value = [(__bridge NSString *)uid copy];
    CFRelease(uid);
    return value;
}

static NSString *object_name(CMIOObjectID object) {
    CMIOObjectPropertyAddress address = {
        kCMIOObjectPropertyName,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain,
    };
    UInt32 size = 0;
    if (CMIOObjectGetPropertyDataSize(object, &address, 0, NULL, &size) != noErr || size == 0) {
        return nil;
    }
    CFStringRef name = NULL;
    UInt32 used = 0;
    if (CMIOObjectGetPropertyData(object, &address, 0, NULL, size, &used, &name) != noErr || !name) {
        return nil;
    }
    NSString *value = [(__bridge NSString *)name copy];
    CFRelease(name);
    return value;
}

static void queue_altered(CMIOStreamID stream, void *token, void *refcon) {
    (void)stream;
    (void)token;
    (void)refcon;
}

static CMIODeviceID find_obs_device(void) {
    CMIOObjectID *devices = NULL;
    UInt32 count = 0;
    if (copy_devices(&devices, &count) != noErr) {
        return 0;
    }
    CMIODeviceID found = 0;
    for (UInt32 i = 0; i < count; i++) {
        NSString *uid = device_uid(devices[i]);
        NSString *name = object_name(devices[i]);
        BOOL uuid_match = uid && [uid caseInsensitiveCompare:kObsDeviceUUID] == NSOrderedSame;
        BOOL name_match = name && [name localizedCaseInsensitiveContainsString:@"OBS Virtual Camera"];
        if (uuid_match || name_match) {
            found = devices[i];
            break;
        }
    }
    free(devices);
    return found;
}

static BOOL copy_streams(CMIODeviceID device, CMIOStreamID **streams, UInt32 *count) {
    CMIOObjectPropertyAddress address = {
        kCMIODevicePropertyStreams,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain,
    };
    UInt32 size = 0;
    if (CMIOObjectGetPropertyDataSize(device, &address, 0, NULL, &size) != noErr || size < sizeof(CMIOStreamID)) {
        return NO;
    }
    *count = size / sizeof(CMIOStreamID);
    *streams = calloc(*count, sizeof(CMIOStreamID));
    if (!*streams) {
        return NO;
    }
    UInt32 used = 0;
    if (CMIOObjectGetPropertyData(device, &address, 0, NULL, size, &used, *streams) != noErr) {
        free(*streams);
        *streams = NULL;
        *count = 0;
        return NO;
    }
    return YES;
}

static UInt32 stream_direction(CMIOStreamID stream) {
    CMIOObjectPropertyAddress address = {
        kCMIOStreamPropertyDirection,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain,
    };
    UInt32 direction = 0;
    UInt32 used = 0;
    UInt32 size = sizeof(direction);
    if (CMIOObjectGetPropertyData(stream, &address, 0, NULL, size, &used, &direction) != noErr) {
        return UINT32_MAX;
    }
    return direction;
}

static CMIOStreamID find_sink_stream(CMIODeviceID device) {
    CMIOStreamID *streams = NULL;
    UInt32 count = 0;
    if (!copy_streams(device, &streams, &count)) {
        return 0;
    }
    CMIOStreamID sink = 0;
    for (UInt32 i = 0; i < count; i++) {
        // Direction 1 is an input stream: the producer writes into the camera.
        if (stream_direction(streams[i]) == 1) {
            sink = streams[i];
            break;
        }
    }
    // OBS Studio uses the second stream when the direction property is missing.
    if (!sink && count >= 2) {
        sink = streams[1];
    }
    free(streams);
    return sink;
}

int avatar_vcam_installed(void) {
    @autoreleasepool {
        return find_obs_device() != 0;
    }
}

int avatar_vcam_open(uint32_t width, uint32_t height, double fps, AvatarVcam **out, char *err, size_t err_len) {
    @autoreleasepool {
        if (!out) {
            set_err(err, err_len, @"missing output pointer");
            return -1;
        }
        *out = NULL;
        CMIODeviceID device = find_obs_device();
        if (!device) {
            set_err(err, err_len, @"OBS Virtual Camera is not installed");
            return 1;
        }
        CMIOStreamID stream = find_sink_stream(device);
        if (!stream) {
            set_err(err, err_len, @"OBS Virtual Camera has no input stream");
            return 1;
        }

        CMSimpleQueueRef queue = NULL;
        OSStatus status = CMIOStreamCopyBufferQueue(stream, queue_altered, NULL, &queue);
        if (status != noErr || !queue) {
            set_err(err, err_len, @"could not open the OBS Virtual Camera queue");
            return 2;
        }

        NSDictionary *attrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferWidthKey: @(width),
            (id)kCVPixelBufferHeightKey: @(height),
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        CVPixelBufferPoolRef pool = NULL;
        if (CVPixelBufferPoolCreate(kCFAllocatorDefault, NULL, (__bridge CFDictionaryRef)attrs, &pool) != kCVReturnSuccess) {
            CFRelease(queue);
            set_err(err, err_len, @"could not allocate virtual camera frames");
            return 2;
        }

        CMFormatDescriptionRef format = NULL;
        CMVideoFormatDescriptionCreate(kCFAllocatorDefault, kCVPixelFormatType_32BGRA, width, height, NULL, &format);

        status = CMIODeviceStartStream(device, stream);
        if (status != noErr) {
            if (format) {
                CFRelease(format);
            }
            CVPixelBufferPoolRelease(pool);
            CFRelease(queue);
            set_err(err, err_len, [NSString stringWithFormat:@"OBS Virtual Camera did not start (%d)", (int)status]);
            return 2;
        }

        AvatarVcam *cam = calloc(1, sizeof(AvatarVcam));
        cam->device = device;
        cam->stream = stream;
        cam->queue = queue;
        cam->format = format;
        cam->pool = pool;
        cam->width = width;
        cam->height = height;
        cam->started = 1;
        (void)fps;
        *out = cam;
        return 0;
    }
}

int avatar_vcam_send_rgba(AvatarVcam *cam, const uint8_t *rgba, size_t len) {
    if (!cam || !cam->started || !rgba) {
        return -1;
    }
    size_t expected = (size_t)cam->width * (size_t)cam->height * 4;
    if (len != expected) {
        return -2;
    }
    if (CMSimpleQueueGetFullness(cam->queue) >= CMSimpleQueueGetCapacity(cam->queue)) {
        return 0;
    }

    CVPixelBufferRef pixel = NULL;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, cam->pool, &pixel) != kCVReturnSuccess || !pixel) {
        return -3;
    }
    CVPixelBufferLockBaseAddress(pixel, 0);
    uint8_t *dst = CVPixelBufferGetBaseAddress(pixel);
    size_t dst_stride = CVPixelBufferGetBytesPerRow(pixel);
    size_t src_stride = (size_t)cam->width * 4;
    for (uint32_t y = 0; y < cam->height; y++) {
        const uint8_t *src_row = rgba + (size_t)y * src_stride;
        uint8_t *dst_row = dst + (size_t)y * dst_stride;
        for (uint32_t x = 0; x < cam->width; x++) {
            dst_row[x * 4 + 0] = src_row[x * 4 + 2];
            dst_row[x * 4 + 1] = src_row[x * 4 + 1];
            dst_row[x * 4 + 2] = src_row[x * 4 + 0];
            dst_row[x * 4 + 3] = src_row[x * 4 + 3];
        }
    }
    CVPixelBufferUnlockBaseAddress(pixel, 0);

    CMSampleTimingInfo timing = {
        .duration = kCMTimeInvalid,
        .presentationTimeStamp = CMClockGetTime(CMClockGetHostTimeClock()),
        .decodeTimeStamp = kCMTimeInvalid,
    };
    CMSampleBufferRef sample = NULL;
    OSStatus status = CMSampleBufferCreateForImageBuffer(
        kCFAllocatorDefault, pixel, true, NULL, NULL, cam->format, &timing, &sample);
    CVPixelBufferRelease(pixel);
    if (status != noErr || !sample) {
        return -4;
    }
    status = CMSimpleQueueEnqueue(cam->queue, sample);
    CFRelease(sample);
    if (status != noErr) {
        return 0;
    }
    cam->frames += 1;
    return 0;
}

void avatar_vcam_state(AvatarVcam *cam, uint32_t *frames, uint32_t *width, uint32_t *height) {
    if (!cam) {
        return;
    }
    if (frames) {
        *frames = cam->frames;
    }
    if (width) {
        *width = cam->width;
    }
    if (height) {
        *height = cam->height;
    }
}

void avatar_vcam_close(AvatarVcam *cam) {
    if (!cam) {
        return;
    }
    if (cam->started) {
        CMIODeviceStopStream(cam->device, cam->stream);
        cam->started = 0;
    }
    if (cam->format) {
        CFRelease(cam->format);
        cam->format = NULL;
    }
    if (cam->pool) {
        CVPixelBufferPoolRelease(cam->pool);
        cam->pool = NULL;
    }
    if (cam->queue) {
        CFRelease(cam->queue);
        cam->queue = NULL;
    }
    free(cam);
}
