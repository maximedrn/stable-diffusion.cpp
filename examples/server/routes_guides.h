#ifndef __SD_EXAMPLES_SERVER_ROUTES_GUIDES_H__
#define __SD_EXAMPLES_SERVER_ROUTES_GUIDES_H__

class SDHttpServer;
struct SDSvrParams;

inline constexpr char k_image_guides_path[] = "/sdcpp/v1/image_guides";

void register_image_guide_endpoint(SDHttpServer& server, const SDSvrParams& params);

#endif
