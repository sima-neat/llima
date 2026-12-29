#pragma once

#include <map>
#include <memory>
#include <vector>

#include "MlaBuffer.hpp"
#include "MlaModel.hpp"
#include "vlm/AudioPreprocessing.hpp"

namespace simaai::llima
{
    class RequestScope;

    class AudioEncoderModel
    {
    public:

        AudioEncoderModel(const std::filesystem::path& path, std::shared_ptr<FileProvider> files);
        void run(const AudioInput& audio, std::map<uint8_t, MlaBufferSlice>& destinations, const RequestScope& request);

    private:

        std::map<std::string, MlaBuffer> buffers_;
        std::vector<std::unique_ptr<MlaModelWithBuffer>> layers_;
        uint32_t frames_;
        uint32_t max_tokens_;
    };
} // namespace simaai::llima
