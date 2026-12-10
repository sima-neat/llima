#include <chrono>

#include <Eigen/Dense>
#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/list.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <spdlog/spdlog.h>

#include "Setup.hpp"
#include "ZonosModel.hpp"
#include "frontends/Cli.hpp"
#include "frontends/Web.hpp"
#include "frontends/ZmqServer.hpp"


namespace nb = nanobind;

NB_MODULE(cpp_ext, m)
{
    m.doc() = "LLIMA Python Interface";
    using namespace simaai::llima;

    m.def(
        "connect_cpp",
        [](const std::vector<std::string>& mla_rt_args, const std::string& log_file_name, int log_level) {
            // Convert python logging level to spdlog logging level.
            // logging.CRITICAL	50	spdlog::level::critical
            spdlog::level::level_enum spdlog_log_level;
            switch (log_level)
            {
                case 0:
                    // logging.NOTSET
                    spdlog_log_level = spdlog::level::off;
                    break;
                case 10:
                    // logging.DEBUG
                    spdlog_log_level = spdlog::level::debug;
                    break;
                case 20:
                    // logging.INFO
                    spdlog_log_level = spdlog::level::info;
                    break;
                case 30:
                    // logging.WARNING
                    spdlog_log_level = spdlog::level::warn;
                    break;
                case 40:
                    // logging.ERROR
                    spdlog_log_level = spdlog::level::err;
                    break;
                case 50:
                    // logging.CRITICAL
                    spdlog_log_level = spdlog::level::critical;
                    break;
                default:
                    std::runtime_error("Unable to convert python logging level to spdlog logging level: "
                                       + std::to_string(log_level));
            }
            connect(mla_rt_args, log_file_name, spdlog_log_level);
        },
        nb::arg("mla_rt_args"), nb::arg("log_file_name"), nb::arg("log_level") = 0);
    m.def("disconnect_cpp", &disconnect);

    nb::class_<ZonosModel>(m, "ZonosModel")
        .def(nb::init<const std::filesystem::path&>(), nb::arg("model_path"))
        .def(
            "synthesize",
            [](ZonosModel& model, const std::string& text, const std::string& voice, const std::string& language,
               uint32_t seed, int max_rows, const std::function<void(const std::vector<float>&)>& on_pcm,
               const std::map<std::string, double>& conditions) {
                model.synthesize(
                    text, voice, language, seed, max_rows,
                    [&](std::span<const float> pcm) { on_pcm({ pcm.begin(), pcm.end() }); }, [] { return true; },
                    ZonosConditioning { conditions, {} });
            },
            nb::arg("text"), nb::arg("voice"), nb::arg("language"), nb::arg("seed"), nb::arg("max_rows"),
            nb::arg("on_pcm"), nb::arg("conditions") = std::map<std::string, double> {},
            nb::call_guard<nb::gil_scoped_release>());

    nb::class_<Cli>(m, "CLI")
        .def(nb::init<std::filesystem::path, std::optional<std::filesystem::path>, std::optional<std::filesystem::path>,
                      std::optional<std::string>, std::optional<std::string>>(),
             nb::arg("model_path"), nb::arg("whisper_model_path") = nb::none(),
             nb::arg("draft_model_path") = nb::none(), nb::arg("system_prompt") = nb::none(),
             nb::arg("chat_template") = nb::none())
        .def("run", &Cli::run);

    nb::class_<Web>(m, "WEB")
        .def(nb::init<std::optional<std::filesystem::path>, std::optional<std::filesystem::path>,
                      std::optional<std::filesystem::path>, std::optional<std::string>, std::optional<std::string>,
                      bool, std::optional<std::filesystem::path>>(),
             nb::arg("model_path"), nb::arg("whisper_model_path") = nb::none(),
             nb::arg("draft_model_path") = nb::none(), nb::arg("system_prompt") = nb::none(),
             nb::arg("chat_template") = nb::none(), nb::arg("enable_thinking") = false,
             nb::arg("tts_model_path") = nb::none())
        .def("run", &Web::run);

    nb::class_<ZmqServer>(m, "ZMQServer")
        .def(nb::init<const std::filesystem::path&, uint32_t, std::optional<std::filesystem::path>>(),
             nb::arg("model_path"), nb::arg("port"), nb::arg("draft_model_path") = nb::none())
        .def("run", &ZmqServer::run)
        .def("stop", &ZmqServer::stop);
}
