/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Direct3D 12's debug layer, where it is there: its messages cleared now,
 * and the errors and corruptions among them said and counted later. */
#ifndef FLUXION_RHI_D3D12_MESSAGES_H
#define FLUXION_RHI_D3D12_MESSAGES_H

#if defined(_WIN32)
# ifndef COBJMACROS
#  define COBJMACROS
# endif
# include <d3d12sdklayers.h>
# include <stdio.h>
# include <stdlib.h>

# include "fluxion_rhi.h"

static const GUID iid_info_queue = {0x0742a90b, 0xc387, 0x483f, {0xb9, 0x46, 0x30, 0xa7, 0xe4, 0xe6, 0x14, 0x58}};

static ID3D12InfoQueue *messages_of(fx_rhi_device *device) {
    fx_rhi_native_device native;
    ID3D12InfoQueue *messages = NULL;
    if (fx_rhi_device_backend(device) != FX_RHI_D3D12 || !fx_rhi_device_native(device, &native)) return NULL;
    if (FAILED(ID3D12Device_QueryInterface((ID3D12Device *)native.device, &iid_info_queue, (void **)&messages))) {
        printf("    no Direct3D 12 debug layer here, its messages passed over\n");
        return NULL;
    }
    ID3D12InfoQueue_ClearStoredMessages(messages);
    return messages;
}

static int errors_among(ID3D12InfoQueue *messages) {
    int errors = 0;
    UINT64 count = ID3D12InfoQueue_GetNumStoredMessages(messages);
    for (UINT64 index = 0; index < count; index++) {
        SIZE_T length = 0;
        if (FAILED(ID3D12InfoQueue_GetMessage(messages, index, NULL, &length))) continue;
        D3D12_MESSAGE *message = malloc(length);
        if (message && SUCCEEDED(ID3D12InfoQueue_GetMessage(messages, index, message, &length)) &&
            (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR || message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)) {
            fprintf(stderr, "d3d12: %s\n", message->pDescription);
            errors++;
        }
        free(message);
    }
    ID3D12InfoQueue_Release(messages);
    return errors;
}
#endif

#endif
