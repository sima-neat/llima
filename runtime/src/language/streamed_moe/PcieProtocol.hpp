#pragma once

// Card <-> host protocol of streamed expert records over a PCIe data queue. Shared by the card
// runtime (PcieExpertTransport) and the host expert server (tools/pcie_expert_server).
//
// The card names each record it needs in a management notification; the host reads the record
// from its record tree (<records>/<layer>/<expert>.bin) and writes it to the data queue as one or
// more frames; the card pulls each frame with its eDMA into an MLA cache slab, then acknowledges it.
//
//   "llima_need" (card -> host): one or more 7-word needs, uint32 each:
//       [0] token   request id, unique within a card run
//       [1] layer, [2] expert
//       [3] pieces  frames the record is split into (1..MaxPieces)
//       [4] piece   bytes per frame (all but the last; a multiple of 4096 when pieces > 1, else
//                   the record size)
//       [5] urgent  1: a demand read a layer waits for (served before read-ahead), else 0
//       [6] run     id of the card run (nonzero, random per transport); a new id starts a new run
//   Data frame (host -> card): id token * MaxPieces + k for piece k, carrying bytes
//       [k * piece, min((k + 1) * piece, record_size)) of the record.
//   "llima_landed" (card -> host): the ids of landed frames. The host reuses a frame's buffer
//       only after its id arrives: a buffer rewritten while the DMA still reads it lands the wrong bytes.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace simaai::llima::pcie
{

    inline constexpr const char* NeedTag   = "llima_need";
    inline constexpr const char* LandedTag = "llima_landed";
    // Words of one need.
    inline constexpr size_t NeedWords = 7;
    // Most frames per record; frame ids carry the piece in their low part.
    inline constexpr uint32_t MaxPieces = 16;
    // Piece sizes are page multiples, so every frame lands page-aligned in the slab.
    inline constexpr uint64_t PieceAlignment = 4096;
    // Needs per notification (the management channel limits the payload).
    inline constexpr size_t MaxNeedsPerNotification = 64;
    // Landed frame ids per notification.
    inline constexpr size_t MaxLandedPerNotification = 128;
    // Tokens must leave room for the piece in a 32-bit frame id.
    inline constexpr uint32_t MaxToken = UINT32_MAX / MaxPieces;

    // One record request.
    struct Need
    {
        uint32_t token  = 0;
        uint32_t layer  = 0;
        uint32_t expert = 0;
        uint32_t pieces = 1;
        uint32_t piece  = 0;
        bool urgent     = false;
        uint32_t run    = 0;

        bool operator==(const Need&) const = default;
    };

    // One frame the host writes for a need: its frame id and the record bytes it carries.
    struct Frame
    {
        uint32_t frame_id = 0;
        uint64_t offset   = 0;
        uint64_t size     = 0;

        bool operator==(const Frame&) const = default;
    };

    // Bytes per piece when a record of record_size bytes is split into `pieces` frames.
    [[nodiscard]] inline uint64_t compute_piece_bytes(uint64_t record_size, uint32_t pieces)
    {
        const uint64_t per = (record_size + pieces - 1) / pieces;
        return (per + PieceAlignment - 1) / PieceAlignment * PieceAlignment;
    }

    // A need for record (layer, expert) of record_size bytes in up to `pieces` frames (fewer when
    // aligned pieces cover the record sooner).
    [[nodiscard]] inline Need make_need(uint32_t token,
                                        uint32_t run,
                                        uint32_t layer,
                                        uint32_t expert,
                                        uint64_t record_size,
                                        uint32_t pieces,
                                        bool urgent)
    {
        pieces              = std::clamp<uint32_t>(pieces, 1, MaxPieces);
        const uint64_t size = pieces > 1 ? compute_piece_bytes(record_size, pieces) : record_size;
        pieces              = static_cast<uint32_t>((record_size + size - 1) / size);
        return { token, layer, expert, pieces, static_cast<uint32_t>(pieces > 1 ? size : record_size), urgent, run };
    }

    // Whether a need matches records of record_size bytes (as make_need would write it).
    [[nodiscard]] inline bool is_valid_need(const Need& need, uint64_t record_size)
    {
        if (need.run == 0 || need.pieces < 1 || need.pieces > MaxPieces) { return false; }
        return make_need(need.token, need.run, need.layer, need.expert, record_size, need.pieces, need.urgent) == need;
    }

    [[nodiscard]] inline std::array<uint32_t, NeedWords> encode_need(const Need& need)
    {
        return { need.token, need.layer, need.expert, need.pieces, need.piece, need.urgent ? 1u : 0u, need.run };
    }

    // Decodes the needs of one notification payload; empty unless it holds whole needs.
    [[nodiscard]] inline std::vector<Need> decode_needs(std::span<const uint32_t> words)
    {
        std::vector<Need> needs;
        if (words.size() % NeedWords != 0) { return needs; }
        for (size_t at = 0; at < words.size(); at += NeedWords)
        {
            const auto w = words.subspan(at, NeedWords);
            needs.push_back({ w[0], w[1], w[2], w[3], w[4], w[5] == 1, w[6] });
        }
        return needs;
    }

    // Frames the host writes for a valid need of a record_size-byte record.
    [[nodiscard]] inline std::vector<Frame> expand_frames(const Need& need, uint64_t record_size)
    {
        std::vector<Frame> frames;
        for (uint32_t k = 0; k < need.pieces; ++k)
        {
            const uint64_t offset = static_cast<uint64_t>(k) * need.piece;
            frames.push_back(
                { need.token * MaxPieces + k, offset, std::min<uint64_t>(need.piece, record_size - offset) });
        }
        return frames;
    }

    // The card's view of an arriving frame: its request token and piece index.
    struct FrameRef
    {
        uint32_t token = 0;
        uint32_t piece = 0;
    };

    [[nodiscard]] inline FrameRef decode_frame_id(uint32_t frame_id)
    {
        return { frame_id / MaxPieces, frame_id % MaxPieces };
    }

} // namespace simaai::llima::pcie
