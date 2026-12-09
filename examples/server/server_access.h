#pragma once

#include "httplib.h"

struct SDSvrParams;

class SDHttpServer final : public httplib::Server {
public:
    explicit SDHttpServer(const SDSvrParams& params);
    static void close_after_response();

private:
    bool process_and_close_socket(socket_t socket) override;

    static thread_local bool close_after_response_;
    static thread_local bool drain_rejected_upload_;
};
