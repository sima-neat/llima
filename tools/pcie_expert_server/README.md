# LLiMa PCIe expert server

Serves the expert records of a streamed-MoE package to a
Modalix card over a PCIe data queue. It runs on the PCIe host, not on the card. The card runtime
requests each record it needs, and its eDMA pulls the record straight into MLA memory.

## Protocol

The protocol is defined once, in
[`runtime/src/language/streamed_moe/PcieProtocol.hpp`](../../runtime/src/language/streamed_moe/PcieProtocol.hpp).
The server and the card transport (`PcieExpertTransport`) both include that header.

- The card sends a `llima_need` notification with one or more 7-word needs:
  `token, layer, expert, pieces, piece_bytes, urgent, run`.
- For each need, the server writes one frame per piece, with frame id `token * 16 + piece`.
  A need whose pieces do not match the server's `--record-size` is dropped and logged (the
  package's records differ from the server's).
- Once a frame has landed, the card sends a `llima_landed` notification with the frame ids. The
  server reuses a frame's buffer only after its id arrives. A buffer rewritten while the card
  still reads it lands the next record's bytes.
- Urgent needs (records a layer is waiting for) are read and written before read-ahead needs.
- Each card run has its own random `run` id. A new id starts a new run: the server releases the
  previous run's buffers and drops its queued needs.

## Build and install

The server needs the host PCIe SDK headers (`simapcie.h`, `simaai/simaai_svc.h`) and
`libsimaaipcie`.

```bash
cmake -S tools/pcie_expert_server -B build-expert-server -DSIMA_PCIE_ROOT=<sdk prefix>
cmake --build build-expert-server
ctest --test-dir build-expert-server
sudo cmake --install build-expert-server --prefix /usr
```

## Run

Generate the host record tree with `llima-expert-records` and copy it to local disk. Edit
`/etc/llima/pcie-expert-server-4.conf` (installed from `llima-pcie-expert-server.conf`), then:

```bash
sudo systemctl enable --now llima-pcie-expert-server@4    # data queue 4
journalctl -u llima-pcie-expert-server@4
```

The `@` suffix is the data queue. It must match `expert_streaming.pcie.queue` in the package's
`devkit/vlm_config.json`. The server runs until it is stopped and logs to standard output (the
journal). One server serves any number of card runs.

## Caveats

- **DMA buffer allocation and the page cache.** Opening a data queue allocates physically
  contiguous 4 MB DMA buffers. If the host's page cache has filled RAM, for example after
  reading the record tree once, that allocation can fail with an order-10 page allocation
  failure, and the host PCIe driver can then hang the host. To avoid it:
  - Start the server once, before the page cache fills.
  - Keep it running.
  - Don't open and close queues repeatedly.

  The server's own buffers hold one frame each (`--buffers`, default 20).
- **Stopping and PCIe resets.** Stop the server before you remove or rescan the PCIe device. The
  order is: stop the server, then remove, then rescan.
- **Local storage only.** Keep the records on local disk: reads on network storage stall
  requests by tens of milliseconds.
- **One server per queue.** Two processes on one queue, or one record split over several
  queues, corrupted records in earlier experiments.
