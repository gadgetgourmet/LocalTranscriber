import AVFoundation
import CoreMedia
import Darwin
import Foundation
@preconcurrency import ScreenCaptureKit

@main
struct SystemAudioCapture {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        do {
            let streamer = try await SystemAudioStreamer()
            try await streamer.start()
            await withCheckedContinuation { (_: CheckedContinuation<Void, Never>) in
                // Keep running until terminated by parent process (SIGTERM/SIGINT/EPIPE).
            }
        } catch {
            let desc = error.localizedDescription
            let lowered = desc.lowercased()
            if lowered.contains("declined") || lowered.contains("permission") || lowered.contains("authorized") || lowered.contains("tcc") {
                fputs("PERMISSION_DENIED: \(desc)\n", stderr)
            } else {
                fputs("ERROR: \(desc)\n", stderr)
            }
            fflush(stderr)
            exit(1)
        }
    }
}

final class SystemAudioStreamer: NSObject, SCStreamOutput, SCStreamDelegate {
    private var stream: SCStream?
    private let audioQueue = DispatchQueue(label: "io.github.gadgetgourmet.localtranscriber.sck.audio", qos: .userInitiated)
    private let videoQueue = DispatchQueue(label: "io.github.gadgetgourmet.localtranscriber.sck.video", qos: .background)
    private var announcedReady = false

    func start() async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let display = content.displays.first else {
            throw NSError(
                domain: "SystemAudioCapture",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "No active display available for ScreenCaptureKit audio capture."]
            )
        }

        let filter = SCContentFilter(display: display, excludingWindows: [])
        let config = SCStreamConfiguration()
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = 48000
        config.channelCount = 1

        let scStream = SCStream(filter: filter, configuration: config, delegate: self)
        try scStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
        try scStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: videoQueue)
        try await scStream.startCapture()
        self.stream = scStream
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of outputType: SCStreamOutputType) {
        guard outputType == .audio, sampleBuffer.isValid else { return }

        var sampleRate = 48000
        var isFloat = true
        var isInt16 = false
        var channelsPerFrame = 1

        if let fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
           let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc) {
            let asbd = asbdPtr.pointee
            if asbd.mSampleRate > 0 {
                sampleRate = Int(asbd.mSampleRate.rounded())
            }
            isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
            isInt16 = !isFloat && (asbd.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0 && asbd.mBitsPerChannel == 16
            channelsPerFrame = max(1, Int(asbd.mChannelsPerFrame))
        }

        var bufferListSize = 0
        var status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: &bufferListSize,
            bufferListOut: nil,
            bufferListSize: 0,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: nil
        )
        guard bufferListSize > 0 else { return }

        let rawList = UnsafeMutableRawPointer.allocate(
            byteCount: bufferListSize,
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { rawList.deallocate() }

        let ablPtr = rawList.bindMemory(to: AudioBufferList.self, capacity: 1)
        var blockBuffer: CMBlockBuffer?

        status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: bufferListSize,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }

        let buffers = UnsafeMutableAudioBufferListPointer(ablPtr)
        guard let firstBuf = buffers.first, firstBuf.mData != nil, firstBuf.mDataByteSize > 0 else { return }

        var mono = [Float]()

        if isFloat {
            if buffers.count > 1 {
                // Non-interleaved (planar) float32 buffers -> average across planes
                let frameCount = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.size
                guard frameCount > 0 else { return }
                mono = [Float](repeating: 0, count: frameCount)
                let scale = 1.0 / Float(buffers.count)
                for buf in buffers {
                    guard let data = buf.mData else { continue }
                    let count = min(frameCount, Int(buf.mDataByteSize) / MemoryLayout<Float>.size)
                    let ptr = data.assumingMemoryBound(to: Float.self)
                    for i in 0..<count {
                        mono[i] += ptr[i] * scale
                    }
                }
            } else {
                // Single buffer (mono or interleaved float32)
                let totalFloats = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.size
                let ptr = firstBuf.mData!.assumingMemoryBound(to: Float.self)
                if channelsPerFrame <= 1 {
                    mono = Array(UnsafeBufferPointer(start: ptr, count: totalFloats))
                } else {
                    let frameCount = totalFloats / channelsPerFrame
                    guard frameCount > 0 else { return }
                    mono = [Float](repeating: 0, count: frameCount)
                    let scale = 1.0 / Float(channelsPerFrame)
                    for i in 0..<frameCount {
                        var sum: Float = 0
                        let base = i * channelsPerFrame
                        for ch in 0..<channelsPerFrame {
                            sum += ptr[base + ch]
                        }
                        mono[i] = sum * scale
                    }
                }
            }
        } else if isInt16 {
            let totalSamples = Int(firstBuf.mDataByteSize) / MemoryLayout<Int16>.size
            let ptr = firstBuf.mData!.assumingMemoryBound(to: Int16.self)
            let frameCount = totalSamples / channelsPerFrame
            guard frameCount > 0 else { return }
            mono = [Float](repeating: 0, count: frameCount)
            let scale: Float = 1.0 / (32768.0 * Float(channelsPerFrame))
            for i in 0..<frameCount {
                var sum: Float = 0
                let base = i * channelsPerFrame
                for ch in 0..<channelsPerFrame {
                    sum += Float(ptr[base + ch])
                }
                mono[i] = sum * scale
            }
        } else {
            return
        }

        guard !mono.isEmpty else { return }

        if !announcedReady {
            announcedReady = true
            fputs("READY {\"sample_rate\": \(sampleRate), \"channels\": 1}\n", stderr)
            fflush(stderr)
        }

        mono.withUnsafeBytes { rawBytes in
            guard let baseAddr = rawBytes.baseAddress else { return }
            var offset = 0
            let total = rawBytes.count
            while offset < total {
                let written = Darwin.write(STDOUT_FILENO, baseAddr.advanced(by: offset), total - offset)
                if written <= 0 {
                    exit(0)
                }
                offset += written
            }
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fputs("ERROR: \(error.localizedDescription)\n", stderr)
        fflush(stderr)
        exit(1)
    }
}
