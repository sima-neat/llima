#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "CameraRecipe.hpp"
#include "FileProvider.hpp"


namespace simaai::llima
{

    // Package loading settings for an action model.
    struct ActionModelOptions
    {
        std::shared_ptr<FileProvider> files; // Empty loads from disk.
    };

    // A camera's encoder input, already prepared by the caller (for instance by an accelerator following
    // ActionModel::camera_recipe): a region of a dma-buf holding CameraInput::bytes of BF16 values in the layout
    // the recipe's last step writes. The engine reads it through the MLA and never writes it; the caller keeps
    // it unchanged until run() returns.
    struct PreparedCamera
    {
        int dmabuf_fd   = -1; // -1: this camera is not prepared.
        uint64_t offset = 0;  // Byte offset in the dma-buf; a multiple of 16, the MLA's DMA address alignment.
        uint64_t bytes  = 0;  // Must equal CameraInput::bytes.
    };

    // What the first vision graph of one camera reads: dense values of `shape`.
    struct CameraInput
    {
        std::string key;
        std::vector<uint32_t> shape;
        std::string dtype = "bfloat16";
        uint64_t bytes    = 0;
        // The frame size this camera accepts, the size camera_recipe() is always defined for; 0 x 0: any size.
        uint32_t source_height = 0;
        uint32_t source_width  = 0;
    };

    // One observation. The caller keeps every referenced buffer alive until run() returns.
    // Per camera, a request carries at most one of images[k] and prepared[k]; a required camera carries one.
    struct ActionRequest
    {
        std::span<const cv::Mat> images;  // RGB uint8 HWC in the compiled camera order; an empty Mat is an
                                          // absent optional camera.
        std::span<const float> state;     // State keys concatenated in the compiled order.
        std::string_view instruction;     // Ignored when tokens are given.
        std::span<const uint32_t> tokens; // model_coordinates only: the valid prompt token IDs, used as given.
        bool model_coordinates = false;   // State is normalized and actions are returned normalized.
        // [compiled_horizon, action_lanes]. Empty draws N(0, 1) from a generator seeded once per model, so
        // results are reproducible only when the caller passes the noise.
        std::span<const float> noise;
        std::stop_token stop;
        // Empty, or one entry per camera. The engine imports each dma-buf into the MLA run time and keeps up
        // to eight imports per camera (identified by the dma-buf and offset, least recently used released
        // first), so a buffer reused on later requests is imported once. Those imports hold a reference to
        // their dma-buf until they are evicted or the model is destroyed.
        std::span<const PreparedCamera> prepared;
        // Only for a policy with a memory of the episode (the others refuse a non-empty history): the action of
        // each step executed since the previous request, in order, in robot units (normalized with
        // model_coordinates). The memory takes its frames from the requests. Empty, the engine counts every
        // waypoint of the previous answer as executed: that equals the true memory only when the whole chunk is
        // executed before the next request. A loop that executes fewer (re-plans every few steps, or stops
        // early) must pass the executed actions here.
        std::span<const float> history; // [executed steps, action_dim]
    };

    // Action chunk, row-major [horizon, action_dim].
    struct ActionResult
    {
        std::vector<float> actions;
        uint32_t horizon    = 0;
        uint32_t action_dim = 0;
        // The mixture component (template) the flow started from, for a policy whose flow source is a template
        // mixture; empty for every other policy.
        std::optional<uint32_t> source_component;
    };

    // Settings fixed by the compile.
    struct ActionModelInfo
    {
        std::string family;
        std::vector<std::string> cameras;    // Camera keys in request order.
        std::vector<std::string> state_keys; // State keys in concatenation order.
        uint32_t state_dim        = 0;
        uint32_t action_dim       = 0;
        uint32_t action_lanes     = 0; // Padded action width of the noise and the head.
        uint32_t horizon          = 0; // Actions returned per request.
        uint32_t compiled_horizon = 0; // Action rows the head computes (rows of the noise), at least horizon.
        uint32_t num_steps        = 0;
        std::vector<CameraInput> camera_inputs; // Per camera, in request order.
    };

    // The model produced a non-finite velocity or action; no action may reach a robot.
    class NonFiniteActionError : public std::runtime_error
    {
    public:

        using std::runtime_error::runtime_error;
    };

    // Runs a compiled vision-language-action policy: image encoder, prefix-only language model,
    // per-request producers and the flow-matching loop with an FP32 Euler update on the host.
    // Runs one request at a time; concurrent calls wait.
    class ActionModel
    {
    public:

        explicit ActionModel(std::filesystem::path model_path, ActionModelOptions options = {});
        ~ActionModel();
        ActionModel(const ActionModel&)            = delete;
        ActionModel& operator=(const ActionModel&) = delete;

        // Throws std::invalid_argument for a request that does not match the compiled model,
        // RequestCancelledError when `stop` is requested and NonFiniteActionError.
        ActionResult run(const ActionRequest& request);
        // Forgets which inputs are resident; the next run uploads every request input. For a policy with a
        // episode memory it also starts a new episode: the next request has nothing executed before it.
        // Such a policy depends on the order of requests: each request follows the previous one of the same
        // episode, once. A dropped request (with an empty history, its answer counts as executed), a repeated
        // one or a request from another episode changes the memory and every later answer.
        void clear_caches();
        [[nodiscard]] const ActionModelInfo& get_info() const;
        // The steps that turn a `height` x `width` frame of `camera` into its CameraInput, exactly as the
        // engine's own transform does. Throws std::invalid_argument for a frame size the contract refuses or a
        // camera whose transform has no step form.
        [[nodiscard]] std::vector<CameraStep> camera_recipe(size_t camera, uint32_t height, uint32_t width) const;

    private:

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace simaai::llima
