#include "slimcv/fiducials.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

// Canonical AprilTag bit code tables (AprilRobotics/apriltag)
static constexpr std::uint64_t k_tag16h5_codes[30] = {
    0x00000000000027c8ULL, 0x00000000000031b6ULL, 0x0000000000003859ULL, 0x000000000000569cULL,
    0x0000000000006c76ULL, 0x0000000000007ddbULL, 0x000000000000af09ULL, 0x000000000000f5a1ULL,
    0x000000000000fb8bULL, 0x0000000000001cb9ULL, 0x00000000000028caULL, 0x000000000000e8dcULL,
    0x0000000000001426ULL, 0x0000000000005770ULL, 0x0000000000009253ULL, 0x000000000000b702ULL,
    0x000000000000063aULL, 0x0000000000008f34ULL, 0x000000000000b4c0ULL, 0x00000000000051ecULL,
    0x000000000000e6f0ULL, 0x0000000000005fa4ULL, 0x000000000000dd43ULL, 0x0000000000001aaaULL,
    0x000000000000e62fULL, 0x0000000000006dbcULL, 0x000000000000b6ebULL, 0x000000000000de10ULL,
    0x000000000000154dULL, 0x000000000000b57aULL,
};

static constexpr std::uint64_t k_tag25h9_codes[35] = {
    0x000000000156f1f4ULL, 0x0000000001f28cd5ULL, 0x00000000016ce32cULL, 0x0000000001ea379cULL,
    0x0000000001390f89ULL, 0x000000000034fad0ULL, 0x00000000007dcdb5ULL, 0x000000000119ba95ULL,
    0x0000000001ae9daaULL, 0x0000000000df02aaULL, 0x000000000082fc15ULL, 0x0000000000465123ULL,
    0x0000000000ceee98ULL, 0x0000000001f17260ULL, 0x00000000014429cdULL, 0x00000000017248a8ULL,
    0x00000000016ad452ULL, 0x00000000009670adULL, 0x00000000016f65b2ULL, 0x0000000000b8322bULL,
    0x00000000005d715bULL, 0x0000000001a1c7e7ULL, 0x0000000000d7890dULL, 0x0000000001813522ULL,
    0x0000000001c9c611ULL, 0x000000000099e4a4ULL, 0x0000000000855234ULL, 0x00000000017b81c0ULL,
    0x0000000000c294bbULL, 0x000000000089fae3ULL, 0x000000000044df5fULL, 0x0000000001360159ULL,
    0x0000000000ec31e8ULL, 0x0000000001bcc0f6ULL, 0x0000000000a64f8dULL,
};

static constexpr std::uint64_t k_tag36h11_codes[587] = {
    0x0000000d7e00984bULL, 0x0000000dda664ca7ULL, 0x0000000dc4a1c821ULL, 0x0000000e17b470e9ULL,
    0x0000000ef91d01b1ULL, 0x0000000f429cdd73ULL, 0x000000005da29225ULL, 0x00000001106cba43ULL,
    0x0000000223bed79dULL, 0x000000021f51213cULL, 0x000000033eb19ca6ULL, 0x00000003f76eb0f8ULL,
    0x0000000469a97414ULL, 0x000000045dcfe0b0ULL, 0x00000004a6465f72ULL, 0x000000051801db96ULL,
    0x00000005eb946b4eULL, 0x000000068a7cc2ecULL, 0x00000006f0ba2652ULL, 0x000000078765559dULL,
    0x000000087b83d129ULL, 0x000000086cc4a5c5ULL, 0x00000008b64df90fULL, 0x00000009c577b611ULL,
    0x0000000a3810f2f5ULL, 0x0000000af4d75b83ULL, 0x0000000b59a03fefULL, 0x0000000bb1096f85ULL,
    0x0000000d1b92fc76ULL, 0x0000000d0dd509d2ULL, 0x0000000e2cfda160ULL, 0x00000002ff497c63ULL,
    0x000000047240671bULL, 0x00000005047a2e55ULL, 0x0000000635ca87c7ULL, 0x0000000691254166ULL,
    0x000000068f43d94aULL, 0x00000006ef24bdb6ULL, 0x00000008cdd8f886ULL, 0x00000009de96b718ULL,
    0x0000000aff6e5a8aULL, 0x0000000bae46f029ULL, 0x0000000d225b6d59ULL, 0x0000000df8ba8c01ULL,
    0x0000000e3744a22fULL, 0x0000000fbb59375dULL, 0x000000018a916828ULL, 0x000000022f29c1baULL,
    0x0000000286887d58ULL, 0x000000041392322eULL, 0x000000075d18ecd1ULL, 0x000000087c302743ULL,
    0x00000008c6317ba9ULL, 0x00000009e40f36d7ULL, 0x0000000c0e5a806aULL, 0x0000000cc78cb87cULL,
    0x000000012d2f2d01ULL, 0x0000000379f36a21ULL, 0x00000006973f59acULL, 0x00000007789ea9f4ULL,
    0x00000008f1c73e84ULL, 0x00000008dd287a20ULL, 0x000000094a4eee4cULL, 0x0000000a455379b5ULL,
    0x0000000a9e92987dULL, 0x0000000bd25cb40bULL, 0x0000000be98d3582ULL, 0x0000000d3d5972b2ULL,
    0x000000014c53d7c7ULL, 0x00000004f1796936ULL, 0x00000004e71fed1aULL, 0x000000066d46fae0ULL,
    0x0000000a55abb933ULL, 0x0000000ebee1accaULL, 0x00000001ad4ba6a4ULL, 0x0000000305b17571ULL,
    0x0000000553611351ULL, 0x000000059ca62775ULL, 0x00000007819cb6a1ULL, 0x0000000edb7bc9ebULL,
    0x00000005b2694212ULL, 0x000000072e12d185ULL, 0x0000000ed6152e2cULL, 0x00000005bcdadbf3ULL,
    0x000000078e0aa0c6ULL, 0x0000000c60a0b909ULL, 0x0000000ef9a34b0dULL, 0x0000000398a6621aULL,
    0x0000000a8a27c944ULL, 0x00000004b564304eULL, 0x000000052902b4e2ULL, 0x0000000857280b56ULL,
    0x0000000a91b2c84bULL, 0x0000000e91df939bULL, 0x00000001fa405f28ULL, 0x000000023793ab86ULL,
    0x000000068c17729fULL, 0x00000009fbf3b840ULL, 0x000000036922413cULL, 0x00000004eb5f946eULL,
    0x0000000533fe2404ULL, 0x000000063de7d35eULL, 0x0000000925eddc72ULL, 0x000000099b8b3896ULL,
    0x0000000aace4c708ULL, 0x0000000c22994af0ULL, 0x00000008f1eae41bULL, 0x0000000d95fb486cULL,
    0x000000013fb77857ULL, 0x00000004fe0983a3ULL, 0x0000000d559bf8a9ULL, 0x0000000e1855d78dULL,
    0x0000000fec8daaadULL, 0x000000071ecb6d95ULL, 0x0000000dc9e50e4cULL, 0x0000000ca3a4c259ULL,
    0x0000000740d12bbfULL, 0x0000000aeedd18e0ULL, 0x0000000b509b9c8eULL, 0x00000005232fea1cULL,
    0x000000019282d18bULL, 0x000000076c22d67bULL, 0x0000000936beb34bULL, 0x000000008a5ea8ddULL,
    0x0000000679eadc28ULL, 0x0000000a08e119c5ULL, 0x000000020a6e3e24ULL, 0x00000007eab9c239ULL,
    0x000000096632c32eULL, 0x0000000470d06e44ULL, 0x00000008a70212fbULL, 0x00000000a7e4251bULL,
    0x00000009ec762cc0ULL, 0x0000000d8a3a1f48ULL, 0x0000000db680f346ULL, 0x00000004a1e93a9dULL,
    0x0000000638ddc04fULL, 0x00000004c2fcc993ULL, 0x000000001ef28c95ULL, 0x0000000bf0d9792dULL,
    0x00000006d27557c3ULL, 0x0000000623f977f4ULL, 0x000000035b43be57ULL, 0x0000000bb0c428d5ULL,
    0x0000000a6f01474dULL, 0x00000005a70c9749ULL, 0x000000020ddabc3bULL, 0x00000002eabd78cfULL,
    0x000000090aa18f88ULL, 0x0000000a9ea89350ULL, 0x00000003cdb39b22ULL, 0x0000000839a08f34ULL,
    0x0000000169bb814eULL, 0x00000001a575ab08ULL, 0x0000000a04d3d5a2ULL, 0x0000000bf7902f2bULL,
    0x0000000095a5e65cULL, 0x000000092e8fce94ULL, 0x000000067ef48d12ULL, 0x00000006400dbcacULL,
    0x0000000b12d8fb9fULL, 0x00000000347f45d3ULL, 0x0000000b35826f56ULL, 0x0000000c546ac6e4ULL,
    0x000000081cc35b66ULL, 0x000000041d14bd57ULL, 0x00000000c052b168ULL, 0x00000007d6ce5018ULL,
    0x0000000ab4ed5edeULL, 0x00000005af817119ULL, 0x0000000d1454b182ULL, 0x00000002badb090bULL,
    0x000000003fcb4c0cULL, 0x00000002f1c28fd8ULL, 0x000000093608c6f7ULL, 0x00000004c93ba2b5ULL,
    0x000000007d950a5dULL, 0x0000000e54b3d3fcULL, 0x000000015560cf9dULL, 0x0000000189e4958aULL,
    0x000000062140e9d2ULL, 0x0000000723bc1cdbULL, 0x00000002063f26faULL, 0x0000000fa08ab19fULL,
    0x00000007955641dbULL, 0x0000000646b01daaULL, 0x000000071cd427ccULL, 0x000000009a42f7d4ULL,
    0x0000000717edc643ULL, 0x000000015eb94367ULL, 0x00000008392e6bb2ULL, 0x0000000832408542ULL,
    0x00000002b9b874beULL, 0x0000000b21f4730dULL, 0x0000000b5d8f24c9ULL, 0x00000007dbaf6931ULL,
    0x00000001b4e33629ULL, 0x000000013452e710ULL, 0x0000000e974af612ULL, 0x00000001df61d29aULL,
    0x000000099f2532adULL, 0x0000000e50ec71b4ULL, 0x00000005df0a36e8ULL, 0x00000004934e4ceaULL,
    0x0000000e34a0b4bdULL, 0x0000000b7b26b588ULL, 0x00000000f255118dULL, 0x0000000d0c8fa31eULL,
    0x000000006a50c94fULL, 0x0000000f28aa9f06ULL, 0x0000000131d194d8ULL, 0x0000000622e3da79ULL,
    0x0000000ac7478303ULL, 0x0000000c8f2521d7ULL, 0x00000006c9c881f5ULL, 0x000000049e38b60aULL,
    0x0000000513d8df65ULL, 0x0000000d7c2b0785ULL, 0x00000009f6f9d75aULL, 0x00000009f6966020ULL,
    0x00000001e1a54e33ULL, 0x0000000c04d63419ULL, 0x0000000946e04cd7ULL, 0x00000001bdac5902ULL,
    0x000000056469b830ULL, 0x0000000ffad59569ULL, 0x000000086970e7d8ULL, 0x00000008a4b41e12ULL,
    0x0000000ad4688e3bULL, 0x000000085f8f5df4ULL, 0x0000000d833a0893ULL, 0x00000002a36fdd7cULL,
    0x0000000d6a857cf2ULL, 0x00000008829bc35cULL, 0x00000005e50d79bcULL, 0x0000000fbb8035e4ULL,
    0x0000000c1a95bebfULL, 0x0000000036b0baf8ULL, 0x0000000e0da964eaULL, 0x0000000b6483689bULL,
    0x00000007c8e2f4c1ULL, 0x00000005b856a23bULL, 0x00000002fc183995ULL, 0x0000000e914b6d70ULL,
    0x0000000b31041969ULL, 0x00000001bb478493ULL, 0x0000000063e2b456ULL, 0x0000000f2a082b9cULL,
    0x00000008e5e646eaULL, 0x000000008172f8f6ULL, 0x00000000dacd923eULL, 0x0000000e5dcf0e2eULL,
    0x0000000bf9446baeULL, 0x00000004822d50d1ULL, 0x000000026e710bf5ULL, 0x0000000b90ba2a24ULL,
    0x0000000f3b25aa73ULL, 0x0000000809ad589bULL, 0x000000094cc1e254ULL, 0x00000005334a3adbULL,
    0x0000000592886b2fULL, 0x0000000bf64704aaULL, 0x0000000566dbf24cULL, 0x000000072203e692ULL,
    0x000000064e61e809ULL, 0x0000000d7259aad6ULL, 0x00000007b924aedcULL, 0x00000002df2184e8ULL,
    0x0000000353d1eca7ULL, 0x0000000fce30d7ceULL, 0x0000000f7b0f436eULL, 0x000000057e8d8f68ULL,
    0x00000008c79e60dbULL, 0x00000009c8362b2bULL, 0x000000063a5804f2ULL, 0x00000009298353dcULL,
    0x00000006f98a71c8ULL, 0x0000000a5731f693ULL, 0x000000021ca5c870ULL, 0x00000001c2107fd3ULL,
    0x00000006181f6c39ULL, 0x000000019e574304ULL, 0x0000000329937606ULL, 0x0000000043d5c70dULL,
    0x00000009b18ff162ULL, 0x00000008e2ccfebfULL, 0x000000072b7b9b54ULL, 0x00000009b71f4f3cULL,
    0x0000000935d7393eULL, 0x000000065938881aULL, 0x00000006a5bd6f2dULL, 0x0000000a19783306ULL,
    0x0000000e6472f4d7ULL, 0x000000081163df5aULL, 0x0000000a838e1cbdULL, 0x0000000982748477ULL,
    0x0000000050c54febULL, 0x00000000d82fbb58ULL, 0x00000002c4c72799ULL, 0x000000097d259ad6ULL,
    0x000000022d9a43edULL, 0x0000000fdb162a9fULL, 0x00000000cb4a727dULL, 0x00000004fae2e371ULL,
    0x0000000535b5be8bULL, 0x000000048795908aULL, 0x0000000ce7c18962ULL, 0x00000004ea154d80ULL,
    0x000000050c064889ULL, 0x00000008d97fc75dULL, 0x0000000c8bd9ec61ULL, 0x000000083ee8e8bbULL,
    0x0000000c8431419aULL, 0x00000001aa78079dULL, 0x00000008111aa4a5ULL, 0x0000000dfa3a69feULL,
    0x000000051630d83fULL, 0x00000002d930fb3fULL, 0x00000002133116e5ULL, 0x0000000ae5395522ULL,
    0x0000000bc07a4e8aULL, 0x000000057bf08ba0ULL, 0x00000006cb18036aULL, 0x0000000f0e2e4b75ULL,
    0x00000003eb692b6fULL, 0x0000000d8178a3faULL, 0x0000000238cce6a6ULL, 0x0000000e97d5cdd7ULL,
    0x0000000fe10d8d5eULL, 0x0000000b39584a1dULL, 0x0000000ca03536fdULL, 0x0000000aa61f3998ULL,
    0x000000072ff23ec2ULL, 0x000000015aa7d770ULL, 0x000000057a3a1282ULL, 0x0000000d1f3902dcULL,
    0x00000006554c9388ULL, 0x0000000fd01283c7ULL, 0x0000000e8baa42c5ULL, 0x000000072cee6adfULL,
    0x0000000f6614b3faULL, 0x000000095c3778a2ULL, 0x00000007da4cea7aULL, 0x0000000d18a5912cULL,
    0x0000000d116426e5ULL, 0x000000027c17bc1cULL, 0x0000000b95b53bc1ULL, 0x0000000c8f937a05ULL,
    0x0000000ed220c9bdULL, 0x00000000c97d72abULL, 0x00000008fb1217aeULL, 0x000000025ca8a5a1ULL,
    0x0000000b261b871bULL, 0x00000001bef0a056ULL, 0x0000000806a51179ULL, 0x0000000eed249145ULL,
    0x00000003f82aecebULL, 0x0000000cc56e9acfULL, 0x00000002e78d01ebULL, 0x0000000102cee17fULL,
    0x000000037caad3d5ULL, 0x000000016ac5b1eeULL, 0x00000002af164eceULL, 0x0000000d4cd81dc9ULL,
    0x000000012263a7e7ULL, 0x000000057ac7d117ULL, 0x00000009391d9740ULL, 0x00000007aedaa77fULL,
    0x00000009675a3c72ULL, 0x0000000277f25191ULL, 0x0000000ebb6e64b9ULL, 0x00000007ad3ef747ULL,
    0x000000012759b181ULL, 0x0000000948257d4dULL, 0x0000000b63a850f6ULL, 0x00000003a52a8f75ULL,
    0x00000004a019532cULL, 0x0000000a021a7529ULL, 0x0000000cc661876dULL, 0x00000004085afd05ULL,
    0x0000000e7048e089ULL, 0x00000003f979cdc6ULL, 0x0000000d9da9071bULL, 0x0000000ed2fc5b68ULL,
    0x000000079d64c3a1ULL, 0x0000000fd44e2361ULL, 0x00000008eea46a74ULL, 0x000000042233b9c2ULL,
    0x0000000ae4d1765dULL, 0x00000007303a094cULL, 0x00000002d7033abeULL, 0x00000003dcc2b0b4ULL,
    0x00000000f0967d09ULL, 0x000000006f0cd7deULL, 0x000000009807aca0ULL, 0x00000003a295cad3ULL,
    0x00000002b106b202ULL, 0x00000003f38a828eULL, 0x000000078af46596ULL, 0x0000000bda2dc713ULL,
    0x00000009a8c8c9d9ULL, 0x00000006a0f2ddceULL, 0x0000000a76af6fe2ULL, 0x0000000086f66fa4ULL,
    0x0000000d52d63f8dULL, 0x000000089f7a6e73ULL, 0x0000000cc6b23362ULL, 0x0000000b4ebf3c39ULL,
    0x0000000564f300faULL, 0x0000000e8de3a706ULL, 0x000000079a033b61ULL, 0x0000000765e160c5ULL,
    0x0000000a266a4f85ULL, 0x0000000a68c38c24ULL, 0x0000000dca0711fbULL, 0x000000085fba85baULL,
    0x000000037a207b46ULL, 0x0000000158fcc4d0ULL, 0x00000000569d79b3ULL, 0x00000007b1a25555ULL,
    0x0000000a8ae22468ULL, 0x00000007c592bdfdULL, 0x00000000c59a5f66ULL, 0x0000000b1115daa3ULL,
    0x0000000f17c87177ULL, 0x00000006769d766bULL, 0x00000002b637356dULL, 0x000000013d8685acULL,
    0x0000000f24cb6ec0ULL, 0x00000000bd0b56d1ULL, 0x000000042ff0e26dULL, 0x0000000b41609267ULL,
    0x000000096f9518afULL, 0x0000000c56f96636ULL, 0x00000004a8e10349ULL, 0x0000000863512171ULL,
    0x0000000ea455d86cULL, 0x0000000bd0e25279ULL, 0x0000000e65e3f761ULL, 0x000000036c84a922ULL,
    0x000000085fd1b38fULL, 0x0000000657c91539ULL, 0x000000015033fe04ULL, 0x000000009051c921ULL,
    0x0000000ab27d80d8ULL, 0x0000000f92f7d0a1ULL, 0x00000008eb6bb737ULL, 0x000000010b5b0f63ULL,
    0x00000006c9c7ad63ULL, 0x0000000f66fe70aeULL, 0x0000000ca579bd92ULL, 0x0000000956198e4dULL,
    0x000000029e4405e5ULL, 0x0000000e44eb885cULL, 0x000000041612456cULL, 0x0000000ea45e0abfULL,
    0x0000000d326529bdULL, 0x00000007b2c33cefULL, 0x000000080bc9b558ULL, 0x00000007169b9740ULL,
    0x0000000c37f99209ULL, 0x000000031ff6dab9ULL, 0x0000000c795190edULL, 0x0000000a7636e95fULL,
    0x00000009df075841ULL, 0x000000055a083932ULL, 0x0000000a7cbdf630ULL, 0x0000000409ea4ef0ULL,
    0x000000092a1991b6ULL, 0x00000004b078dee9ULL, 0x0000000ae18ce9e4ULL, 0x00000005a6e1ef35ULL,
    0x00000001a403bd59ULL, 0x000000031ea70a83ULL, 0x00000002bc3c4f3aULL, 0x00000005c921b3cbULL,
    0x0000000042da05c5ULL, 0x00000001f667d16bULL, 0x0000000416a368cfULL, 0x0000000fbc0a7a3bULL,
    0x00000009419f0c7cULL, 0x000000081be2fa03ULL, 0x000000034e2c172fULL, 0x000000028648d8aeULL,
    0x0000000c7acbb885ULL, 0x000000045f31eb6aULL, 0x0000000d1cfc0a7bULL, 0x000000042c4d260dULL,
    0x0000000cf6584097ULL, 0x000000094b132b14ULL, 0x00000003c5c5df75ULL, 0x00000008ae596fefULL,
    0x0000000aea8054ebULL, 0x00000000ae9cc573ULL, 0x0000000496fb731bULL, 0x0000000ebf105662ULL,
    0x0000000af9c83a37ULL, 0x0000000c0d64cd6bULL, 0x00000007b608159aULL, 0x0000000e74431642ULL,
    0x0000000d6fb9d900ULL, 0x0000000291e99de0ULL, 0x000000010500ba9aULL, 0x00000005cd05d037ULL,
    0x0000000a87254fb2ULL, 0x00000009d7824a37ULL, 0x00000008b2c7b47cULL, 0x000000030c788145ULL,
    0x00000002f4e5a8beULL, 0x0000000badb884daULL, 0x0000000026e0d5c9ULL, 0x00000006fdbaa32eULL,
    0x000000034758eb31ULL, 0x0000000565cd1b4fULL, 0x00000002bfd90fb0ULL, 0x0000000093052a6bULL,
    0x0000000d3c13c4b9ULL, 0x00000002daea43bfULL, 0x0000000a279762bcULL, 0x0000000f1bd9f22cULL,
    0x00000004b7fec94fULL, 0x0000000545761d5aULL, 0x00000007327df411ULL, 0x00000001b52a442eULL,
    0x000000049b0ce108ULL, 0x000000024c764bc8ULL, 0x0000000374563045ULL, 0x0000000a3e8f91c6ULL,
    0x00000000e6bd2241ULL, 0x0000000e0e52ee3cULL, 0x000000007e8e3caaULL, 0x000000096c2b7372ULL,
    0x000000033acbdfdaULL, 0x0000000b15d91e54ULL, 0x0000000464759ac1ULL, 0x00000006886a1998ULL,
    0x000000057f5d3958ULL, 0x00000005a1f5c1f5ULL, 0x00000000b58158adULL, 0x0000000e712053fbULL,
    0x00000005352ddb25ULL, 0x0000000414b98ea0ULL, 0x000000074f89f546ULL, 0x000000038a56b3c3ULL,
    0x000000038db0dc17ULL, 0x0000000aa016a755ULL, 0x0000000dc72366f5ULL, 0x00000000cee93d75ULL,
    0x0000000b2fe7a56bULL, 0x0000000a847ed390ULL, 0x00000008713ef88cULL, 0x0000000a217cc861ULL,
    0x00000008bca25d7bULL, 0x0000000455526818ULL, 0x0000000ea3a7a180ULL, 0x0000000a9536e5e0ULL,
    0x00000009b64a1975ULL, 0x00000005bfc756bcULL, 0x0000000046aa169bULL, 0x000000053a17f76fULL,
    0x00000004d6815274ULL, 0x0000000cca9cf3f6ULL, 0x00000004013fcb8bULL, 0x00000003d26cdfa5ULL,
    0x00000005786231f7ULL, 0x00000007d4ab09abULL, 0x0000000960b5ffbcULL, 0x00000008914df0d4ULL,
    0x00000002fc6f2213ULL, 0x0000000ac235637eULL, 0x0000000151b28ed3ULL, 0x000000046f79b6dbULL,
    0x00000001382e0c9fULL, 0x000000053abf983aULL, 0x0000000383c47adeULL, 0x00000003fcf88978ULL,
    0x0000000eb9079df7ULL, 0x000000009af0714dULL, 0x0000000da19d1bb7ULL, 0x00000009a02749f8ULL,
    0x00000001c62dab9bULL, 0x00000001a137e44bULL, 0x00000002867718c7ULL, 0x000000035815525bULL,
    0x00000007cd35c550ULL, 0x00000002164f73a0ULL, 0x0000000e8b772fe0ULL,
};

// Canonical AprilTag bit layouts (x, y) in [1..N] inside (N+2)x(N+2) bordered tag
static constexpr std::uint8_t k_tag16h5_xy[16][2] = {
    {1, 1}, {2, 1}, {3, 1}, {2, 2}, {4, 1}, {4, 2}, {4, 3}, {3, 2},
    {4, 4}, {3, 4}, {2, 4}, {3, 3}, {1, 4}, {1, 3}, {1, 2}, {2, 3}
};

static constexpr std::uint8_t k_tag25h9_xy[25][2] = {
    {1, 1}, {2, 1}, {3, 1}, {4, 1}, {2, 2}, {3, 2},
    {5, 1}, {5, 2}, {5, 3}, {5, 4}, {4, 2}, {4, 3},
    {5, 5}, {4, 5}, {3, 5}, {2, 5}, {4, 4}, {3, 4},
    {1, 5}, {1, 4}, {1, 3}, {1, 2}, {2, 4}, {2, 3},
    {3, 3}
};

static constexpr std::uint8_t k_tag36h11_xy[36][2] = {
    {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {2, 2}, {3, 2}, {4, 2}, {3, 3},
    {6, 1}, {6, 2}, {6, 3}, {6, 4}, {6, 5}, {5, 2}, {5, 3}, {5, 4}, {4, 3},
    {6, 6}, {5, 6}, {4, 6}, {3, 6}, {2, 6}, {5, 5}, {4, 5}, {3, 5}, {4, 4},
    {1, 6}, {1, 5}, {1, 4}, {1, 3}, {1, 2}, {2, 5}, {2, 4}, {2, 3}, {3, 4}
};

// Canonical OpenCV ArUco dictionaries (rotation 0 bit-packed row-major)
static constexpr std::uint64_t k_aruco_4x4_50[50] = {
    0x000000b532ULL, 0x0000000f9aULL, 0x000000332dULL, 0x0000009946ULL,
    0x000000549eULL, 0x00000079cdULL, 0x0000009e2eULL, 0x000000c4f2ULL,
    0x000000fedaULL, 0x000000cf56ULL, 0x000000f991ULL, 0x00000011a7ULL,
    0x0000000eb7ULL, 0x0000002a0fULL, 0x00000024b1ULL, 0x000000263eULL,
    0x0000004665ULL, 0x0000006600ULL, 0x0000006c5eULL, 0x00000076afULL,
    0x000000868bULL, 0x000000b02bULL, 0x000000ccd5ULL, 0x000000dd82ULL,
    0x000000fe47ULL, 0x0000009471ULL, 0x000000ace4ULL, 0x000000a554ULL,
    0x0000002123ULL, 0x000000346fULL, 0x0000004415ULL, 0x00000057b2ULL,
    0x0000009ecfULL, 0x000000f0cbULL, 0x00000008aeULL, 0x0000000929ULL,
    0x0000001875ULL, 0x00000004ffULL, 0x0000000df6ULL, 0x0000001c5aULL,
    0x0000001718ULL, 0x0000002a28ULL, 0x000000328cULL, 0x00000038b2ULL,
    0x00000024e8ULL, 0x0000002eebULL, 0x0000002d3fULL, 0x0000004b64ULL,
    0x000000502eULL, 0x0000005013ULL,
};

static constexpr std::uint64_t k_aruco_5x5_50[50] = {
    0x000145b2bcULL, 0x00001c06e6ULL, 0x0001af0eddULL, 0x00010395f7ULL,
    0x0001aeb524ULL, 0x0001d4082dULL, 0x0000d3d7ecULL, 0x0000e2146bULL,
    0x00010d6132ULL, 0x0001313fa5ULL, 0x00013cee03ULL, 0x0001a2dac0ULL,
    0x0001e62b11ULL, 0x00005e7166ULL, 0x0001fcfca8ULL, 0x000051e37fULL,
    0x000097a758ULL, 0x0000bea26fULL, 0x0000f64dc4ULL, 0x0001061de8ULL,
    0x00012dda75ULL, 0x000150e440ULL, 0x00016b0ca1ULL, 0x0000ba12deULL,
    0x00019cd023ULL, 0x0001a59972ULL, 0x0001c3ce8bULL, 0x0000224246ULL,
    0x00003b9672ULL, 0x000024223bULL, 0x000027376eULL, 0x0000368873ULL,
    0x000040d0ceULL, 0x00004aaac8ULL, 0x00004643baULL, 0x00007a6feaULL,
    0x0000998aacULL, 0x000082d101ULL, 0x00009aad1dULL, 0x0000863c72ULL,
    0x0000ad2825ULL, 0x0000a52f9eULL, 0x0000d849f7ULL, 0x0000c309d9ULL,
    0x0000da7e31ULL, 0x0000e9627aULL, 0x0000e9b997ULL, 0x0000f94806ULL,
    0x0000f59125ULL, 0x0000f6b7d7ULL,
};

static constexpr std::uint64_t k_aruco_6x6_50[50] = {
    0x01e3dd82a6ULL, 0x00efba3891ULL, 0x015907eacdULL, 0x0c91b3069eULL,
    0x0d607d6e15ULL, 0x0d8e8e0e68ULL, 0x04268b41f5ULL, 0x088a50f29aULL,
    0x0307d524fdULL, 0x03c2f34b3cULL, 0x045dfc74e3ULL, 0x048d85b257ULL,
    0x0710558fc6ULL, 0x086dcfad07ULL, 0x08d72a93f6ULL, 0x0a2b89dcdeULL,
    0x009fd1e9c4ULL, 0x0154dbd18fULL, 0x0300a310e2ULL, 0x04807efafdULL,
    0x056df11db6ULL, 0x066883274cULL, 0x076e8cb781ULL, 0x09a53d9cf3ULL,
    0x0a9cb84024ULL, 0x0c67549490ULL, 0x0c1d288941ULL, 0x0e7480852bULL,
    0x0ea2fca848ULL, 0x0e963b77b1ULL, 0x0fa36652afULL, 0x0065bff7bdULL,
    0x00541d72d6ULL, 0x00cf7246a2ULL, 0x01338a39ebULL, 0x015a893e74ULL,
    0x03a417ee9eULL, 0x04f11e26c0ULL, 0x0530db6d20ULL, 0x0589bfae34ULL,
    0x06409e8a0bULL, 0x060537a891ULL, 0x06159069baULL, 0x06bff78d7bULL,
    0x070ad96a4fULL, 0x075846f71aULL, 0x07a95192fcULL, 0x08609760aaULL,
    0x08a2d44c3fULL, 0x093eb78b14ULL,
};

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline std::size_t reflect_idx(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx - 1;
        if (idx >= n) idx = 2 * n - 1 - idx;
    }
    return static_cast<std::size_t>(idx);
}

inline double sample_bilinear_clamped(
    const double* buf, std::size_t h, std::size_t w, double y, double x) noexcept {
    const double yc = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const double xc = std::clamp(x, 0.0, static_cast<double>(w - 1));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
    const std::size_t y1 = std::min(h - 1, y0 + 1);
    const std::size_t x1 = std::min(w - 1, x0 + 1);
    const double wy = yc - static_cast<double>(y0);
    const double wx = xc - static_cast<double>(x0);
    const double top = buf[y0 * w + x0] + wx * (buf[y0 * w + x1] - buf[y0 * w + x0]);
    const double bot = buf[y1 * w + x0] + wx * (buf[y1 * w + x1] - buf[y1 * w + x0]);
    return top + wy * (bot - top);
}

std::vector<double> gaussian_blur_separable(
    const double* src, std::size_t h, std::size_t w, double sigma) {
    if (sigma <= 0.0) {
        return std::vector<double>(src, src + h * w);
    }
    const int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kern(static_cast<std::size_t>(2 * rad + 1));
    double ksum = 0.0;
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for (int k = -rad; k <= rad; ++k) {
        const double v = std::exp(-static_cast<double>(k * k) * inv_2s2);
        kern[static_cast<std::size_t>(k + rad)] = v;
        ksum += v;
    }
    for (double& v : kern) v /= ksum;

    std::vector<double> tmp(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        const double* r_in = src + y * w;
        double* r_out = tmp.data() + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            double acc = 0.0;
            for (int k = -rad; k <= rad; ++k) {
                acc += r_in[reflect_idx(static_cast<std::ptrdiff_t>(x) + k, w)]
                     * kern[static_cast<std::size_t>(k + rad)];
            }
            r_out[x] = acc;
        }
    }

    std::vector<double> dst(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        double* r_out = dst.data() + y * w;
        for (int k = -rad; k <= rad; ++k) {
            const double wk = kern[static_cast<std::size_t>(k + rad)];
            const double* r_in = tmp.data() + reflect_idx(static_cast<std::ptrdiff_t>(y) + k, h) * w;
            for (std::size_t x = 0; x < w; ++x) {
                r_out[x] += r_in[x] * wk;
            }
        }
    }
    return dst;
}

// ======================= Chessboard SB Detector =======================

struct SaddleCandidate {
    double row = 0.0;
    double col = 0.0;
    std::array<double, 2> u1{0.0, 1.0}; // (dy, dx) unit axis 1
    std::array<double, 2> u2{1.0, 0.0}; // (dy, dx) unit axis 2
    double score = 0.0;
};

bool fit_saddle_and_axes(
    const double* img, std::size_t h, std::size_t w,
    double& cy, double& cx,
    std::array<double, 2>& u1_out, std::array<double, 2>& u2_out) {

    const int rad = 3;
    const double sig = 1.6;
    const double inv_2s2 = 1.0 / (2.0 * sig * sig);

    double c3 = 0.0, c4 = 0.0, c5 = 0.0;
    bool ok = false;

    for (int iter = 0; iter < 3; ++iter) {
        // 6x6 normal equations for f(dy, dx) = c0 + c1*dy + c2*dx + c3*dy^2 + c4*dy*dx + c5*dx^2
        double ata[36]{};
        double atb[6]{};
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                const double wt = std::exp(-static_cast<double>(dy * dy + dx * dx) * inv_2s2);
                const double fy = static_cast<double>(dy);
                const double fx = static_cast<double>(dx);
                const double val = sample_bilinear_clamped(img, h, w, cy + fy, cx + fx);
                const double phi[6] = {1.0, fy, fx, fy * fy, fy * fx, fx * fx};
                for (int r = 0; r < 6; ++r) {
                    atb[r] += wt * phi[r] * val;
                    for (int c = r; c < 6; ++c) {
                        ata[r * 6 + c] += wt * phi[r] * phi[c];
                    }
                }
            }
        }
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < r; ++c) ata[r * 6 + c] = ata[c * 6 + r];
        }

        double coeff[6]{};
        if (!linalg::solve(ata, 6, atb, 1, coeff)) return false;

        const double hyy = 2.0 * coeff[3];
        const double hyx = coeff[4];
        const double hxx = 2.0 * coeff[5];
        const double det = hyy * hxx - hyx * hyx;
        if (!(det < -1e-12)) return false;

        const double step_y = -(hxx * coeff[1] - hyx * coeff[2]) / det;
        const double step_x = -(hyy * coeff[2] - hyx * coeff[1]) / det;
        if (!std::isfinite(step_y) || !std::isfinite(step_x)) return false;
        if (std::hypot(step_y, step_x) > 2.5) break;

        cy = std::clamp(cy + step_y, 1.0, static_cast<double>(h - 2));
        cx = std::clamp(cx + step_x, 1.0, static_cast<double>(w - 2));
        c3 = coeff[3];
        c4 = coeff[4];
        c5 = coeff[5];
        ok = true;
        if (std::hypot(step_y, step_x) < 1e-4) break;
    }
    if (!ok) return false;

    // Asymptote directions of saddle c3*dy^2 + c4*dy*dx + c5*dx^2 = 0
    // Eigen-decomposition of [[c3, 0.5*c4], [0.5*c4, c5]]
    const double b = 0.5 * c4;
    const double tr = c3 + c5;
    const double disc = std::hypot(c3 - c5, 2.0 * b);
    const double lam1 = 0.5 * (tr + disc);
    const double lam2 = 0.5 * (tr - disc);
    if (!(lam1 > 0.0 && lam2 < 0.0)) return false;

    const double angle = 0.5 * std::atan2(2.0 * b, c3 - c5);
    const double ey1 = std::cos(angle), ex1 = std::sin(angle);
    const double ey2 = -ex1, ex2 = ey1;

    const double s1 = std::sqrt(-lam2);
    const double s2 = std::sqrt(lam1);
    auto norm2 = [](double y, double x) -> std::array<double, 2> {
        const double n = std::hypot(y, x);
        return (n > 1e-12) ? std::array<double, 2>{y / n, x / n} : std::array<double, 2>{1.0, 0.0};
    };
    u1_out = norm2(s1 * ey1 + s2 * ey2, s1 * ex1 + s2 * ex2);
    u2_out = norm2(s1 * ey1 - s2 * ey2, s1 * ex1 - s2 * ex2);
    return true;
}

} // namespace

ChessboardResult detect_chessboard_sb(
    const double* image, std::size_t height, std::size_t width,
    int pattern_cols, int pattern_rows, bool normalize) {

    if (!image) {
        throw std::invalid_argument("detect_chessboard_sb: null image pointer");
    }
    if (pattern_cols < 2 || pattern_rows < 2) {
        throw std::invalid_argument("detect_chessboard_sb: pattern_size dimensions must be >= 2");
    }
    if (height < 8 || width < 8) {
        return {};
    }

    const std::size_t n = height * width;
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = image[i];
        if (!std::isfinite(v)) {
            throw std::invalid_argument("detect_chessboard_sb: image contains non-finite values");
        }
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    const double range = max_v - min_v;
    if (!(range > 1e-9)) {
        return {};
    }

    std::vector<double> img(n);
    if (normalize) {
        const double inv_r = 1.0 / range;
        for (std::size_t i = 0; i < n; ++i) {
            img[i] = (image[i] - min_v) * inv_r;
        }
    } else {
        const double inv_r = 1.0 / range;
        for (std::size_t i = 0; i < n; ++i) {
            img[i] = (image[i] - min_v) * inv_r;
        }
    }

    const std::vector<double> refine_img = gaussian_blur_separable(img.data(), height, width, 1.1);
    const std::array<double, 4> sigmas{1.2, 2.0, 3.2, 4.8};
    std::vector<SaddleCandidate> raw_cands;

    constexpr int kRing = 16;
    std::array<double, kRing> cos_r{}, sin_r{}, cos_2r{}, sin_2r{};
    for (int k = 0; k < kRing; ++k) {
        const double th = kTwoPi * static_cast<double>(k) / static_cast<double>(kRing);
        cos_r[static_cast<std::size_t>(k)] = std::cos(th);
        sin_r[static_cast<std::size_t>(k)] = std::sin(th);
        cos_2r[static_cast<std::size_t>(k)] = std::cos(2.0 * th);
        sin_2r[static_cast<std::size_t>(k)] = std::sin(2.0 * th);
    }

    for (const double sigma : sigmas) {
        const std::vector<double> sm = gaussian_blur_separable(img.data(), height, width, sigma);
        std::vector<double> saddle_resp(n, 0.0);
        double max_resp = 0.0;

        for (std::size_t y = 2; y + 2 < height; ++y) {
            for (std::size_t x = 2; x + 2 < width; ++x) {
                const double c = sm[y * width + x];
                const double iyy = sm[(y - 1) * width + x] - 2.0 * c + sm[(y + 1) * width + x];
                const double ixx = sm[y * width + (x - 1)] - 2.0 * c + sm[y * width + (x + 1)];
                const double iyx = 0.25 * (sm[(y + 1) * width + (x + 1)] - sm[(y + 1) * width + (x - 1)]
                                         - sm[(y - 1) * width + (x + 1)] + sm[(y - 1) * width + (x - 1)]);
                const double s = iyx * iyx - iyy * ixx;
                if (s > 0.0) {
                    const double tr = iyy + ixx;
                    if (tr * tr < 1.5 * s) {
                        saddle_resp[y * width + x] = s;
                        if (s > max_resp) max_resp = s;
                    }
                }
            }
        }
        if (max_resp <= 1e-12) continue;

        const double resp_th = 0.02 * max_resp;
        const double ring_r = std::max(3.0, 1.8 * sigma);

        for (std::size_t y = 3; y + 3 < height; ++y) {
            for (std::size_t x = 3; x + 3 < width; ++x) {
                const double v = saddle_resp[y * width + x];
                if (v < resp_th) continue;
                bool peak = true;
                for (int dy = -1; dy <= 1 && peak; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dy == 0 && dx == 0) continue;
                        if (saddle_resp[(y + static_cast<std::size_t>(dy)) * width + (x + static_cast<std::size_t>(dx))] > v) {
                            peak = false;
                            break;
                        }
                    }
                }
                if (!peak) continue;

                // Radon / Fourier quadrupole vs dipole filter
                double c1 = 0.0, s1 = 0.0, c2 = 0.0, s2 = 0.0;
                double vmin = 1e9, vmax = -1e9;
                for (int k = 0; k < kRing; ++k) {
                    const double sy = static_cast<double>(y) + ring_r * sin_r[static_cast<std::size_t>(k)];
                    const double sx = static_cast<double>(x) + ring_r * cos_r[static_cast<std::size_t>(k)];
                    const double val = sample_bilinear_clamped(img.data(), height, width, sy, sx);
                    vmin = std::min(vmin, val);
                    vmax = std::max(vmax, val);
                    c1 += val * cos_r[static_cast<std::size_t>(k)];
                    s1 += val * sin_r[static_cast<std::size_t>(k)];
                    c2 += val * cos_2r[static_cast<std::size_t>(k)];
                    s2 += val * sin_2r[static_cast<std::size_t>(k)];
                }
                if (vmax - vmin < 0.08) continue;
                const double h1 = std::hypot(c1, s1);
                const double h2 = std::hypot(c2, s2);
                if (h2 <= 1.5 * h1 || h2 < 0.3) continue;

                double cy = static_cast<double>(y);
                double cx = static_cast<double>(x);
                std::array<double, 2> u1{}, u2{};
                if (fit_saddle_and_axes(refine_img.data(), height, width, cy, cx, u1, u2)) {
                    raw_cands.push_back({cy, cx, u1, u2, h2});
                }
            }
        }
    }

    if (raw_cands.empty()) return {};

    // Deduplicate across scales
    std::sort(raw_cands.begin(), raw_cands.end(), [](const SaddleCandidate& a, const SaddleCandidate& b) {
        return a.score > b.score;
    });
    std::vector<SaddleCandidate> cands;
    for (const auto& c : raw_cands) {
        bool dup = false;
        for (const auto& k : cands) {
            if (std::hypot(c.row - k.row, c.col - k.col) < 4.0) {
                dup = true;
                break;
            }
        }
        if (!dup) cands.push_back(c);
    }

    const std::size_t n_needed = static_cast<std::size_t>(pattern_cols) * static_cast<std::size_t>(pattern_rows);
    if (cands.size() < n_needed) return {};

    // Build 4-directional candidate links per corner
    const std::size_t nc = cands.size();
    std::vector<std::array<std::ptrdiff_t, 4>> adj(nc, {-1, -1, -1, -1});

    auto verify_checker_edge = [&](std::size_t i, std::size_t j) -> bool {
        const double dy = cands[j].row - cands[i].row;
        const double dx = cands[j].col - cands[i].col;
        const double dist = std::hypot(dy, dx);
        if (dist < 4.0) return false;
        const double ny = -dx / dist;
        const double nx = dy / dist;
        const double off = std::clamp(0.18 * dist, 1.5, 4.0);
        int consistent = 0;
        double polarity_sum = 0.0;
        for (double t : {0.35, 0.5, 0.65}) {
            const double my = cands[i].row + t * dy;
            const double mx = cands[i].col + t * dx;
            const double vp = sample_bilinear_clamped(img.data(), height, width, my + off * ny, mx + off * nx);
            const double vm = sample_bilinear_clamped(img.data(), height, width, my - off * ny, mx - off * nx);
            const double diff = vp - vm;
            if (std::abs(diff) > 0.08) {
                if (consistent == 0 || (diff * polarity_sum > 0.0)) {
                    ++consistent;
                    polarity_sum += diff;
                }
            }
        }
        return consistent >= 2;
    };

    const double cos_cone = std::cos(28.0 * kPi / 180.0);
    for (std::size_t i = 0; i < nc; ++i) {
        const std::array<std::array<double, 2>, 4> dirs{
            cands[i].u1,
            cands[i].u2,
            std::array<double, 2>{-cands[i].u1[0], -cands[i].u1[1]},
            std::array<double, 2>{-cands[i].u2[0], -cands[i].u2[1]}
        };
        for (std::size_t d = 0; d < 4; ++d) {
            double best_dist = std::numeric_limits<double>::infinity();
            std::ptrdiff_t best_j = -1;
            for (std::size_t j = 0; j < nc; ++j) {
                if (i == j) continue;
                const double dy = cands[j].row - cands[i].row;
                const double dx = cands[j].col - cands[i].col;
                const double dist = std::hypot(dy, dx);
                if (dist < 4.0 || dist >= best_dist) continue;
                const double dp = (dy * dirs[d][0] + dx * dirs[d][1]) / dist;
                if (dp >= cos_cone && verify_checker_edge(i, j)) {
                    best_dist = dist;
                    best_j = static_cast<std::ptrdiff_t>(j);
                }
            }
            adj[i][d] = best_j;
        }
    }

    // Grow 2D grid from best 2x2 seed quads
    std::vector<std::size_t> best_grid;
    int best_rows = 0, best_cols = 0;

    auto find_nearest_unused = [&](double py, double px, double max_r,
                                   const std::vector<std::uint8_t>& used,
                                   std::ptrdiff_t ref_idx) -> std::ptrdiff_t {
        std::ptrdiff_t best_id = -1;
        double best_d = max_r;
        for (std::size_t k = 0; k < nc; ++k) {
            if (used[k]) continue;
            const double d = std::hypot(cands[k].row - py, cands[k].col - px);
            if (d < best_d) {
                if (ref_idx < 0 || verify_checker_edge(static_cast<std::size_t>(ref_idx), k)) {
                    best_d = d;
                    best_id = static_cast<std::ptrdiff_t>(k);
                }
            }
        }
        return best_id;
    };

    for (std::size_t s = 0; s < nc; ++s) {
        // Try adjacent pairs (d, (d+1)%4)
        for (int d = 0; d < 4; ++d) {
            const std::ptrdiff_t r_nb = adj[s][static_cast<std::size_t>(d)];
            const std::ptrdiff_t d_nb = adj[s][static_cast<std::size_t>((d + 1) % 4)];
            if (r_nb < 0 || d_nb < 0 || r_nb == d_nb) continue;

            const double len_r = std::hypot(cands[static_cast<std::size_t>(r_nb)].row - cands[s].row,
                                            cands[static_cast<std::size_t>(r_nb)].col - cands[s].col);
            const double len_d = std::hypot(cands[static_cast<std::size_t>(d_nb)].row - cands[s].row,
                                            cands[static_cast<std::size_t>(d_nb)].col - cands[s].col);
            const double tol = 0.35 * std::max(len_r, len_d);

            // Predict 4th corner of 2x2 quad
            const double diag_y = cands[static_cast<std::size_t>(r_nb)].row
                                + cands[static_cast<std::size_t>(d_nb)].row - cands[s].row;
            const double diag_x = cands[static_cast<std::size_t>(r_nb)].col
                                + cands[static_cast<std::size_t>(d_nb)].col - cands[s].col;
            std::vector<std::uint8_t> used(nc, 0);
            used[s] = 1;
            used[static_cast<std::size_t>(r_nb)] = 1;
            used[static_cast<std::size_t>(d_nb)] = 1;
            const std::ptrdiff_t diag_nb = find_nearest_unused(diag_y, diag_x, tol, used, r_nb);
            if (diag_nb < 0) continue;
            used[static_cast<std::size_t>(diag_nb)] = 1;

            // Dynamic 2D grid stored as vector of rows of corner indices
            std::vector<std::vector<std::ptrdiff_t>> grid{
                {static_cast<std::ptrdiff_t>(s), r_nb},
                {d_nb, diag_nb}
            };

            bool progress = true;
            while (progress) {
                progress = false;
                const int cur_r = static_cast<int>(grid.size());
                const int cur_c = static_cast<int>(grid[0].size());

                // Try extending right column
                {
                    std::vector<std::ptrdiff_t> col(static_cast<std::size_t>(cur_r), -1);
                    bool ok = true;
                    for (int r = 0; r < cur_r; ++r) {
                        const auto& p1 = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(r)][static_cast<std::size_t>(cur_c - 1)])];
                        const auto& p0 = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(r)][static_cast<std::size_t>(cur_c - 2)])];
                        const double spacing = std::hypot(p1.row - p0.row, p1.col - p0.col);
                        double py = 2.0 * p1.row - p0.row;
                        double px = 2.0 * p1.col - p0.col;
                        if (r > 0 && col[static_cast<std::size_t>(r - 1)] >= 0) {
                            const auto& pu = cands[static_cast<std::size_t>(col[static_cast<std::size_t>(r - 1)])];
                            const auto& pul = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(r - 1)][static_cast<std::size_t>(cur_c - 1)])];
                            py = 0.5 * (py + p1.row + pu.row - pul.row);
                            px = 0.5 * (px + p1.col + pu.col - pul.col);
                        }
                        const std::ptrdiff_t nxt = find_nearest_unused(
                            py, px, 0.38 * spacing, used, grid[static_cast<std::size_t>(r)][static_cast<std::size_t>(cur_c - 1)]);
                        if (nxt < 0) { ok = false; break; }
                        col[static_cast<std::size_t>(r)] = nxt;
                        used[static_cast<std::size_t>(nxt)] = 1;
                    }
                    if (ok) {
                        for (int r = 0; r < cur_r; ++r) {
                            grid[static_cast<std::size_t>(r)].push_back(col[static_cast<std::size_t>(r)]);
                        }
                        progress = true;
                        continue;
                    } else {
                        for (const auto id : col) if (id >= 0) used[static_cast<std::size_t>(id)] = 0;
                    }
                }

                // Try extending left column
                {
                    std::vector<std::ptrdiff_t> col(static_cast<std::size_t>(cur_r), -1);
                    bool ok = true;
                    for (int r = 0; r < cur_r; ++r) {
                        const auto& p1 = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(r)][0])];
                        const auto& p0 = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(r)][1])];
                        const double spacing = std::hypot(p1.row - p0.row, p1.col - p0.col);
                        double py = 2.0 * p1.row - p0.row;
                        double px = 2.0 * p1.col - p0.col;
                        if (r > 0 && col[static_cast<std::size_t>(r - 1)] >= 0) {
                            const auto& pu = cands[static_cast<std::size_t>(col[static_cast<std::size_t>(r - 1)])];
                            const auto& pur = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(r - 1)][0])];
                            py = 0.5 * (py + p1.row + pu.row - pur.row);
                            px = 0.5 * (px + p1.col + pu.col - pur.col);
                        }
                        const std::ptrdiff_t nxt = find_nearest_unused(
                            py, px, 0.38 * spacing, used, grid[static_cast<std::size_t>(r)][0]);
                        if (nxt < 0) { ok = false; break; }
                        col[static_cast<std::size_t>(r)] = nxt;
                        used[static_cast<std::size_t>(nxt)] = 1;
                    }
                    if (ok) {
                        for (int r = 0; r < cur_r; ++r) {
                            grid[static_cast<std::size_t>(r)].insert(
                                grid[static_cast<std::size_t>(r)].begin(), col[static_cast<std::size_t>(r)]);
                        }
                        progress = true;
                        continue;
                    } else {
                        for (const auto id : col) if (id >= 0) used[static_cast<std::size_t>(id)] = 0;
                    }
                }

                // Try extending bottom row
                {
                    std::vector<std::ptrdiff_t> row_v(static_cast<std::size_t>(cur_c), -1);
                    bool ok = true;
                    for (int c = 0; c < cur_c; ++c) {
                        const auto& p1 = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(cur_r - 1)][static_cast<std::size_t>(c)])];
                        const auto& p0 = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(cur_r - 2)][static_cast<std::size_t>(c)])];
                        const double spacing = std::hypot(p1.row - p0.row, p1.col - p0.col);
                        double py = 2.0 * p1.row - p0.row;
                        double px = 2.0 * p1.col - p0.col;
                        if (c > 0 && row_v[static_cast<std::size_t>(c - 1)] >= 0) {
                            const auto& pl = cands[static_cast<std::size_t>(row_v[static_cast<std::size_t>(c - 1)])];
                            const auto& pul = cands[static_cast<std::size_t>(grid[static_cast<std::size_t>(cur_r - 1)][static_cast<std::size_t>(c - 1)])];
                            py = 0.5 * (py + p1.row + pl.row - pul.row);
                            px = 0.5 * (px + p1.col + pl.col - pul.col);
                        }
                        const std::ptrdiff_t nxt = find_nearest_unused(
                            py, px, 0.38 * spacing, used, grid[static_cast<std::size_t>(cur_r - 1)][static_cast<std::size_t>(c)]);
                        if (nxt < 0) { ok = false; break; }
                        row_v[static_cast<std::size_t>(c)] = nxt;
                        used[static_cast<std::size_t>(nxt)] = 1;
                    }
                    if (ok) {
                        grid.push_back(std::move(row_v));
                        progress = true;
                        continue;
                    } else {
                        for (const auto id : row_v) if (id >= 0) used[static_cast<std::size_t>(id)] = 0;
                    }
                }

                // Try extending top row
                {
                    std::vector<std::ptrdiff_t> row_v(static_cast<std::size_t>(cur_c), -1);
                    bool ok = true;
                    for (int c = 0; c < cur_c; ++c) {
                        const auto& p1 = cands[static_cast<std::size_t>(grid[0][static_cast<std::size_t>(c)])];
                        const auto& p0 = cands[static_cast<std::size_t>(grid[1][static_cast<std::size_t>(c)])];
                        const double spacing = std::hypot(p1.row - p0.row, p1.col - p0.col);
                        double py = 2.0 * p1.row - p0.row;
                        double px = 2.0 * p1.col - p0.col;
                        if (c > 0 && row_v[static_cast<std::size_t>(c - 1)] >= 0) {
                            const auto& pl = cands[static_cast<std::size_t>(row_v[static_cast<std::size_t>(c - 1)])];
                            const auto& pdl = cands[static_cast<std::size_t>(grid[0][static_cast<std::size_t>(c - 1)])];
                            py = 0.5 * (py + p1.row + pl.row - pdl.row);
                            px = 0.5 * (px + p1.col + pl.col - pdl.col);
                        }
                        const std::ptrdiff_t nxt = find_nearest_unused(
                            py, px, 0.38 * spacing, used, grid[0][static_cast<std::size_t>(c)]);
                        if (nxt < 0) { ok = false; break; }
                        row_v[static_cast<std::size_t>(c)] = nxt;
                        used[static_cast<std::size_t>(nxt)] = 1;
                    }
                    if (ok) {
                        grid.insert(grid.begin(), std::move(row_v));
                        progress = true;
                        continue;
                    } else {
                        for (const auto id : row_v) if (id >= 0) used[static_cast<std::size_t>(id)] = 0;
                    }
                }
            }

            const int gr = static_cast<int>(grid.size());
            const int gc = static_cast<int>(grid[0].size());
            if ((gr == pattern_rows && gc == pattern_cols) ||
                (gr == pattern_cols && gc == pattern_rows)) {
                best_grid.clear();
                best_grid.reserve(n_needed);
                if (gr == pattern_rows && gc == pattern_cols) {
                    best_rows = gr;
                    best_cols = gc;
                    for (int r = 0; r < gr; ++r) {
                        for (int c = 0; c < gc; ++c) {
                            best_grid.push_back(static_cast<std::size_t>(grid[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]));
                        }
                    }
                } else {
                    best_rows = pattern_rows;
                    best_cols = pattern_cols;
                    for (int r = 0; r < pattern_rows; ++r) {
                        for (int c = 0; c < pattern_cols; ++c) {
                            best_grid.push_back(static_cast<std::size_t>(grid[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)]));
                        }
                    }
                }
                break;
            }
        }
        if (!best_grid.empty()) break;
    }

    if (best_grid.size() != n_needed) {
        return {};
    }

    // Canonicalize orientation: top-left (0,0) has minimal (row + col) among right-handed orientations
    auto at_rc = [&](int r, int c) -> const SaddleCandidate& {
        return cands[best_grid[static_cast<std::size_t>(r) * static_cast<std::size_t>(best_cols) + static_cast<std::size_t>(c)]];
    };
    double best_tl_score = std::numeric_limits<double>::infinity();
    std::vector<std::size_t> canon_grid = best_grid;

    for (int trans = 0; trans < 2; ++trans) {
        if (trans == 1 && best_rows != best_cols) continue;
        for (int flip_r = 0; flip_r < 2; ++flip_r) {
            for (int flip_c = 0; flip_c < 2; ++flip_c) {
                auto get_rc = [&](int r, int c) -> std::size_t {
                    const int rr = flip_r ? (best_rows - 1 - r) : r;
                    const int cc = flip_c ? (best_cols - 1 - c) : c;
                    if (trans == 0) {
                        return best_grid[static_cast<std::size_t>(rr) * static_cast<std::size_t>(best_cols) + static_cast<std::size_t>(cc)];
                    }
                    return best_grid[static_cast<std::size_t>(cc) * static_cast<std::size_t>(best_cols) + static_cast<std::size_t>(rr)];
                };
                const auto& p00 = cands[get_rc(0, 0)];
                const auto& p01 = cands[get_rc(0, best_cols - 1)];
                const auto& p10 = cands[get_rc(best_rows - 1, 0)];
                // Right-handed in (col, row): (p01 - p00) x (p10 - p00) > 0
                const double dcx = p01.col - p00.col;
                const double dcy = p01.row - p00.row;
                const double drx = p10.col - p00.col;
                const double dry = p10.row - p00.row;
                if (dcx * dry - dcy * drx <= 0.0) continue;
                const double tl_metric = p00.row + p00.col;
                if (tl_metric < best_tl_score) {
                    best_tl_score = tl_metric;
                    for (int r = 0; r < best_rows; ++r) {
                        for (int c = 0; c < best_cols; ++c) {
                            canon_grid[static_cast<std::size_t>(r) * static_cast<std::size_t>(best_cols) + static_cast<std::size_t>(c)] = get_rc(r, c);
                        }
                    }
                }
            }
        }
    }
    (void)at_rc;

    std::vector<double> init_corners;
    init_corners.reserve(n_needed * 2);
    for (const std::size_t id : canon_grid) {
        init_corners.push_back(cands[id].row);
        init_corners.push_back(cands[id].col);
    }

    ChessboardResult out;
    out.found = true;
    out.corners = std::move(init_corners);
    return out;
}

// ======================= AprilTag & ArUco Shared Quad Pipeline =======================

namespace {

struct Point2 {
    double y = 0.0;
    double x = 0.0;
};

struct DisjointSet {
    std::vector<std::uint32_t> parent;
    explicit DisjointSet(std::size_t n) : parent(n) {
        std::iota(parent.begin(), parent.end(), 0U);
    }
    std::uint32_t find(std::uint32_t x) noexcept {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(std::uint32_t a, std::uint32_t b) noexcept {
        a = find(a);
        b = find(b);
        if (a != b) parent[b] = a;
    }
};

double otsu_threshold(const std::vector<double>& img) {
    double mn = img[0], mx = img[0];
    for (double v : img) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mx - mn <= 1e-9) return 0.5 * (mn + mx);
    std::array<double, 256> hist{};
    const double scale = 255.0 / (mx - mn);
    for (double v : img) {
        const int bin = std::clamp(static_cast<int>((v - mn) * scale), 0, 255);
        hist[static_cast<std::size_t>(bin)] += 1.0;
    }
    const double total = static_cast<double>(img.size());
    double sum_all = 0.0;
    for (int i = 0; i < 256; ++i) sum_all += static_cast<double>(i) * hist[static_cast<std::size_t>(i)];

    double sum_b = 0.0, w_b = 0.0, best_var = -1.0;
    int best_t = 127;
    for (int t = 0; t < 256; ++t) {
        w_b += hist[static_cast<std::size_t>(t)];
        if (w_b <= 0.0) continue;
        const double w_f = total - w_b;
        if (w_f <= 0.0) break;
        sum_b += static_cast<double>(t) * hist[static_cast<std::size_t>(t)];
        const double m_b = sum_b / w_b;
        const double m_f = (sum_all - sum_b) / w_f;
        const double var = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if (var > best_var) {
            best_var = var;
            best_t = t;
        }
    }
    return mn + (static_cast<double>(best_t) + 0.5) / scale;
}

std::vector<std::uint8_t> adaptive_dark_mask(const std::vector<double>& img, std::size_t h, std::size_t w) {
    const double global_th = otsu_threshold(img);
    const std::size_t tile = (std::min(h, w) < 128) ? 4 : 8;
    const std::size_t th = (h + tile - 1) / tile;
    const std::size_t tw = (w + tile - 1) / tile;

    std::vector<double> tmin(th * tw, std::numeric_limits<double>::infinity());
    std::vector<double> tmax(th * tw, -std::numeric_limits<double>::infinity());
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ty = y / tile;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t tx = x / tile;
            const std::size_t tid = ty * tw + tx;
            const double v = img[y * w + x];
            if (v < tmin[tid]) tmin[tid] = v;
            if (v > tmax[tid]) tmax[tid] = v;
        }
    }

    std::vector<double> smin(th * tw);
    std::vector<double> smax(th * tw);
    for (std::size_t ty = 0; ty < th; ++ty) {
        for (std::size_t tx = 0; tx < tw; ++tx) {
            double mn = std::numeric_limits<double>::infinity();
            double mx = -std::numeric_limits<double>::infinity();
            for (int dy = -1; dy <= 1; ++dy) {
                const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(ty) + dy;
                if (ny < 0 || ny >= static_cast<std::ptrdiff_t>(th)) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(tx) + dx;
                    if (nx < 0 || nx >= static_cast<std::ptrdiff_t>(tw)) continue;
                    const std::size_t nid = static_cast<std::size_t>(ny) * tw + static_cast<std::size_t>(nx);
                    mn = std::min(mn, tmin[nid]);
                    mx = std::max(mx, tmax[nid]);
                }
            }
            smin[ty * tw + tx] = mn;
            smax[ty * tw + tx] = mx;
        }
    }

    double mn_g = img[0], mx_g = img[0];
    for (double v : img) {
        if (v < mn_g) mn_g = v;
        if (v > mx_g) mx_g = v;
    }
    const double min_contrast = std::max(1e-6, 0.06 * (mx_g - mn_g));

    std::vector<std::uint8_t> dark(h * w, 0);
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ty = y / tile;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t tid = ty * tw + (x / tile);
            const double mn = smin[tid];
            const double mx = smax[tid];
            const double thresh = (mx - mn >= min_contrast) ? 0.5 * (mn + mx) : global_th;
            dark[y * w + x] = (img[y * w + x] < thresh) ? 1 : 0;
        }
    }
    return dark;
}

// Fit 2D line a*y + b*x + c = 0 (a^2 + b^2 = 1) to points via TLS
bool fit_line_tls(const std::vector<Point2>& pts, double& a, double& b, double& c) {
    if (pts.size() < 2) return false;
    double my = 0.0, mx = 0.0;
    for (const auto& p : pts) {
        my += p.y;
        mx += p.x;
    }
    const double inv_n = 1.0 / static_cast<double>(pts.size());
    my *= inv_n;
    mx *= inv_n;
    double syy = 0.0, syx = 0.0, sxx = 0.0;
    for (const auto& p : pts) {
        const double dy = p.y - my;
        const double dx = p.x - mx;
        syy += dy * dy;
        syx += dy * dx;
        sxx += dx * dx;
    }
    if (syy + sxx <= 1e-12) return false;
    const double theta = 0.5 * std::atan2(2.0 * syx, syy - sxx);
    // Smallest eigenvector is normal (cos(theta + pi/2), sin(theta + pi/2))
    a = -std::sin(theta);
    b = std::cos(theta);
    c = -(a * my + b * mx);
    return true;
}

bool intersect_lines(double a1, double b1, double c1, double a2, double b2, double c2, Point2& out) {
    const double det = a1 * b2 - a2 * b1;
    if (std::abs(det) < 1e-9) return false;
    out.y = (b1 * c2 - b2 * c1) / det;
    out.x = (c1 * a2 - c2 * a1) / det;
    return std::isfinite(out.y) && std::isfinite(out.x);
}

double point_segment_dist2(Point2 p, Point2 a, Point2 b) noexcept {
    const double dy = b.y - a.y;
    const double dx = b.x - a.x;
    const double len2 = dy * dy + dx * dx;
    if (len2 <= 1e-12) {
        return (p.y - a.y) * (p.y - a.y) + (p.x - a.x) * (p.x - a.x);
    }
    const double t = std::clamp(((p.y - a.y) * dy + (p.x - a.x) * dx) / len2, 0.0, 1.0);
    const double py = a.y + t * dy;
    const double px = a.x + t * dx;
    return (p.y - py) * (p.y - py) + (p.x - px) * (p.x - px);
}

std::vector<std::array<Point2, 4>> extract_quads(
    const std::vector<double>& img, std::size_t h, std::size_t w) {

    const std::vector<std::uint8_t> dark = adaptive_dark_mask(img, h, w);
    const std::size_t n = h * w;
    std::vector<std::uint32_t> labels(n, 0);
    DisjointSet dsu(1); // 0 = background
    std::uint32_t next_lbl = 1;

    // Two-pass 8-connected CCL
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t idx = y * w + x;
            if (!dark[idx]) continue;

            std::uint32_t min_nb = 0;
            const std::ptrdiff_t offs[4][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}};
            for (const auto& off : offs) {
                const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(y) + off[0];
                const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(x) + off[1];
                if (ny >= 0 && nx >= 0 && nx < static_cast<std::ptrdiff_t>(w)) {
                    const std::uint32_t nl = labels[static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx)];
                    if (nl != 0) {
                        if (min_nb == 0) min_nb = nl;
                        else {
                            dsu.unite(min_nb, nl);
                            min_nb = std::min(min_nb, nl);
                        }
                    }
                }
            }
            if (min_nb == 0) {
                dsu.parent.push_back(next_lbl);
                labels[idx] = next_lbl++;
            } else {
                labels[idx] = min_nb;
            }
        }
    }

    struct CompInfo {
        std::size_t area = 0;
        std::size_t min_y = std::numeric_limits<std::size_t>::max();
        std::size_t min_x = std::numeric_limits<std::size_t>::max();
        std::size_t max_y = 0;
        std::size_t max_x = 0;
        std::size_t start_y = 0;
        std::size_t start_x = 0;
    };

    std::vector<std::uint32_t> root_map(next_lbl, 0);
    std::vector<CompInfo> comps;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t idx = y * w + x;
            if (!labels[idx]) continue;
            const std::uint32_t r = dsu.find(labels[idx]);
            labels[idx] = r;
            if (root_map[r] == 0) {
                comps.push_back({});
                root_map[r] = static_cast<std::uint32_t>(comps.size());
                comps.back().start_y = y;
                comps.back().start_x = x;
            }
            auto& ci = comps[static_cast<std::size_t>(root_map[r] - 1)];
            ++ci.area;
            ci.min_y = std::min(ci.min_y, y);
            ci.min_x = std::min(ci.min_x, x);
            ci.max_y = std::max(ci.max_y, y);
            ci.max_x = std::max(ci.max_x, x);
        }
    }

    // 8-connected clockwise offsets: N, NE, E, SE, S, SW, W, NW
    constexpr int kDy[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
    constexpr int kDx[8] = {0, 1, 1, 1, 0, -1, -1, -1};

    std::vector<std::array<Point2, 4>> quads;

    for (std::size_t cid_m1 = 0; cid_m1 < comps.size(); ++cid_m1) {
        const auto& ci = comps[cid_m1];
        if (ci.area < 24 || ci.area > (n * 9) / 10) continue;
        if (ci.max_y - ci.min_y < 6 || ci.max_x - ci.min_x < 6) continue;

        const std::uint32_t root = labels[ci.start_y * w + ci.start_x];

        // Moore-Neighbor outer contour trace
        std::vector<Point2> contour;
        std::size_t cy = ci.start_y;
        std::size_t cx = ci.start_x;
        int entry_dir = 6; // entered from W (left)
        std::size_t first_ny = 0, first_nx = 0;
        bool has_first = false;
        const std::size_t max_steps = 4 * ci.area + 32;

        for (std::size_t step = 0; step < max_steps; ++step) {
            contour.push_back({static_cast<double>(cy), static_cast<double>(cx)});
            int found_dir = -1;
            std::size_t ny_sel = 0, nx_sel = 0;
            for (int k = 1; k <= 8; ++k) {
                const int d = (entry_dir + k) & 7;
                const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(cy) + kDy[d];
                const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(cx) + kDx[d];
                if (ny >= 0 && nx >= 0 &&
                    ny < static_cast<std::ptrdiff_t>(h) && nx < static_cast<std::ptrdiff_t>(w) &&
                    labels[static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx)] == root) {
                    found_dir = d;
                    ny_sel = static_cast<std::size_t>(ny);
                    nx_sel = static_cast<std::size_t>(nx);
                    break;
                }
            }
            if (found_dir < 0) break;
            if (!has_first) {
                first_ny = ny_sel;
                first_nx = nx_sel;
                has_first = true;
            } else if (cy == ci.start_y && cx == ci.start_x && ny_sel == first_ny && nx_sel == first_nx) {
                contour.pop_back();
                break;
            }
            cy = ny_sel;
            cx = nx_sel;
            entry_dir = (found_dir + 4) & 7;
        }

        const std::size_t m = contour.size();
        if (m < 16) continue;

        // Initial 4-corner split from contour extremes
        double mean_y = 0.0, mean_x = 0.0;
        for (const auto& p : contour) {
            mean_y += p.y;
            mean_x += p.x;
        }
        mean_y /= static_cast<double>(m);
        mean_x /= static_cast<double>(m);

        std::size_t i0 = 0;
        double max_d2 = -1.0;
        for (std::size_t i = 0; i < m; ++i) {
            const double d2 = (contour[i].y - mean_y) * (contour[i].y - mean_y)
                            + (contour[i].x - mean_x) * (contour[i].x - mean_x);
            if (d2 > max_d2) {
                max_d2 = d2;
                i0 = i;
            }
        }

        std::size_t i2 = i0;
        max_d2 = -1.0;
        for (std::size_t i = 0; i < m; ++i) {
            const double d2 = (contour[i].y - contour[i0].y) * (contour[i].y - contour[i0].y)
                            + (contour[i].x - contour[i0].x) * (contour[i].x - contour[i0].x);
            if (d2 > max_d2) {
                max_d2 = d2;
                i2 = i;
            }
        }
        if (i0 == i2) continue;

        auto furthest_in_arc = [&](std::size_t a, std::size_t b) -> std::size_t {
            std::size_t best = a;
            double best_d2 = -1.0;
            for (std::size_t idx = (a + 1) % m; idx != b; idx = (idx + 1) % m) {
                const double d2 = point_segment_dist2(contour[idx], contour[a], contour[b]);
                if (d2 > best_d2) {
                    best_d2 = d2;
                    best = idx;
                }
            }
            return best;
        };

        std::size_t i1 = furthest_in_arc(i0, i2);
        std::size_t i3 = furthest_in_arc(i2, i0);

        std::array<Point2, 4> verts{contour[i0], contour[i1], contour[i2], contour[i3]};

        // Refine 4 corners via contour-side TLS line fits + intersections
        bool quad_ok = true;
        for (int pass = 0; pass < 2 && quad_ok; ++pass) {
            std::array<std::vector<Point2>, 4> sides;
            for (const auto& p : contour) {
                int best_s = 0;
                double best_d2 = point_segment_dist2(p, verts[0], verts[1]);
                for (int s = 1; s < 4; ++s) {
                    const double d2 = point_segment_dist2(p, verts[static_cast<std::size_t>(s)],
                                                          verts[static_cast<std::size_t>((s + 1) & 3)]);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_s = s;
                    }
                }
                // Exclude points very close to corners so rounded corners don't bias line fits
                const Point2& va = verts[static_cast<std::size_t>(best_s)];
                const Point2& vb = verts[static_cast<std::size_t>((best_s + 1) & 3)];
                const double slen = std::hypot(vb.y - va.y, vb.x - va.x);
                const double d_a = std::hypot(p.y - va.y, p.x - va.x);
                const double d_b = std::hypot(p.y - vb.y, p.x - vb.x);
                if (d_a > 0.1 * slen && d_b > 0.1 * slen) {
                    sides[static_cast<std::size_t>(best_s)].push_back(p);
                }
            }

            std::array<double, 4> la{}, lb{}, lc{};
            for (int s = 0; s < 4; ++s) {
                if (!fit_line_tls(sides[static_cast<std::size_t>(s)], la[static_cast<std::size_t>(s)],
                                  lb[static_cast<std::size_t>(s)], lc[static_cast<std::size_t>(s)])) {
                    quad_ok = false;
                    break;
                }
            }
            if (!quad_ok) break;

            std::array<Point2, 4> next_v{};
            for (int s = 0; s < 4; ++s) {
                const int prev_s = (s + 3) & 3;
                if (!intersect_lines(la[static_cast<std::size_t>(prev_s)], lb[static_cast<std::size_t>(prev_s)], lc[static_cast<std::size_t>(prev_s)],
                                     la[static_cast<std::size_t>(s)], lb[static_cast<std::size_t>(s)], lc[static_cast<std::size_t>(s)],
                                     next_v[static_cast<std::size_t>(s)])) {
                    quad_ok = false;
                    break;
                }
            }
            if (quad_ok) verts = next_v;
        }
        if (!quad_ok) continue;

        // Check convexity & clockwise orientation in (col, row) = (x, y)
        double signed_area2 = 0.0;
        for (int s = 0; s < 4; ++s) {
            const Point2& a = verts[static_cast<std::size_t>(s)];
            const Point2& b = verts[static_cast<std::size_t>((s + 1) & 3)];
            signed_area2 += a.x * b.y - b.x * a.y;
        }
        if (signed_area2 < 0.0) {
            std::swap(verts[1], verts[3]);
            signed_area2 = -signed_area2;
        }
        if (signed_area2 * 0.5 < 24.0) continue;

        bool convex = true;
        for (int s = 0; s < 4; ++s) {
            const Point2& p0 = verts[static_cast<std::size_t>(s)];
            const Point2& p1 = verts[static_cast<std::size_t>((s + 1) & 3)];
            const Point2& p2 = verts[static_cast<std::size_t>((s + 2) & 3)];
            const double cross = (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
            if (cross <= 1e-6 || std::hypot(p1.y - p0.y, p1.x - p0.x) < 5.0) {
                convex = false;
                break;
            }
        }
        if (!convex) continue;

        // Subpixel edge-line refinement along true continuous image gradient peaks
        std::array<double, 4> ra{}, rb{}, rc{};
        bool ref_ok = true;
        for (int s = 0; s < 4; ++s) {
            const Point2& va = verts[static_cast<std::size_t>(s)];
            const Point2& vb = verts[static_cast<std::size_t>((s + 1) & 3)];
            const double dy = vb.y - va.y;
            const double dx = vb.x - va.x;
            const double len = std::hypot(dy, dx);
            // Outward normal for CW polygon in (x, y): (dy, -dx) in (x, y) -> (ny = -dx/len, nx = dy/len)
            const double ny = -dx / len;
            const double nx = dy / len;
            const int n_samp = std::clamp(static_cast<int>(std::round(len)), 8, 64);

            std::vector<Point2> sub_pts;
            sub_pts.reserve(static_cast<std::size_t>(n_samp));
            for (int k = 1; k < n_samp; ++k) {
                const double t = 0.1 + 0.8 * static_cast<double>(k) / static_cast<double>(n_samp);
                const double sy = va.y + t * dy;
                const double sx = va.x + t * dx;

                // Search +-2.0 px along normal for steepest dark-to-light outward transition
                double best_grad = -1.0;
                double best_s = 0.0;
                constexpr int kSteps = 9; // -2.0 .. +2.0 step 0.5
                std::array<double, kSteps> grads{};
                for (int gi = 0; gi < kSteps; ++gi) {
                    const double off = -2.0 + 0.5 * static_cast<double>(gi);
                    const double vp = sample_bilinear_clamped(img.data(), h, w, sy + (off + 0.5) * ny, sx + (off + 0.5) * nx);
                    const double vm = sample_bilinear_clamped(img.data(), h, w, sy + (off - 0.5) * ny, sx + (off - 0.5) * nx);
                    grads[static_cast<std::size_t>(gi)] = vp - vm;
                }
                int best_gi = -1;
                for (int gi = 1; gi + 1 < kSteps; ++gi) {
                    if (grads[static_cast<std::size_t>(gi)] > best_grad) {
                        best_grad = grads[static_cast<std::size_t>(gi)];
                        best_gi = gi;
                    }
                }
                if (best_gi > 0 && best_grad > 1e-6) {
                    const double gm = grads[static_cast<std::size_t>(best_gi - 1)];
                    const double g0 = grads[static_cast<std::size_t>(best_gi)];
                    const double gp = grads[static_cast<std::size_t>(best_gi + 1)];
                    const double denom = 2.0 * (gm - 2.0 * g0 + gp);
                    double delta = 0.0;
                    if (std::abs(denom) > 1e-9) {
                        delta = std::clamp((gm - gp) / denom, -0.5, 0.5);
                    }
                    best_s = -2.0 + 0.5 * (static_cast<double>(best_gi) + delta);
                    sub_pts.push_back({sy + best_s * ny, sx + best_s * nx});
                }
            }
            if (sub_pts.size() < 4 || !fit_line_tls(sub_pts, ra[static_cast<std::size_t>(s)],
                                                    rb[static_cast<std::size_t>(s)], rc[static_cast<std::size_t>(s)])) {
                ref_ok = false;
                break;
            }
        }
        if (ref_ok) {
            std::array<Point2, 4> refined{};
            for (int s = 0; s < 4; ++s) {
                const int prev_s = (s + 3) & 3;
                if (!intersect_lines(ra[static_cast<std::size_t>(prev_s)], rb[static_cast<std::size_t>(prev_s)], rc[static_cast<std::size_t>(prev_s)],
                                     ra[static_cast<std::size_t>(s)], rb[static_cast<std::size_t>(s)], rc[static_cast<std::size_t>(s)],
                                     refined[static_cast<std::size_t>(s)])) {
                    ref_ok = false;
                    break;
                }
            }
            if (ref_ok) {
                bool close = true;
                for (int s = 0; s < 4; ++s) {
                    if (std::hypot(refined[static_cast<std::size_t>(s)].y - verts[static_cast<std::size_t>(s)].y,
                                   refined[static_cast<std::size_t>(s)].x - verts[static_cast<std::size_t>(s)].x) > 4.0) {
                        close = false;
                        break;
                    }
                }
                if (close) verts = refined;
            }
        }

        quads.push_back(verts);
    }
    return quads;
}

struct UnitSquareHomography {
    double a = 0, b = 0, c = 0;
    double d = 0, e = 0, f = 0;
    double g = 0, h = 0;

    bool init(const std::array<Point2, 4>& q) noexcept {
        // q[0]=(0,0), q[1]=(1,0), q[2]=(1,1), q[3]=(0,1) in (u, v) -> (x, y)
        const double x0 = q[0].x, y0 = q[0].y;
        const double x1 = q[1].x, y1 = q[1].y;
        const double x2 = q[2].x, y2 = q[2].y;
        const double x3 = q[3].x, y3 = q[3].y;

        const double dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
        const double dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
        const double det = dx1 * dy2 - dx2 * dy1;
        if (std::abs(det) < 1e-12) return false;

        g = (dx3 * dy2 - dx2 * dy3) / det;
        h = (dx1 * dy3 - dx3 * dy1) / det;
        a = x1 - x0 + g * x1;
        b = x3 - x0 + h * x3;
        c = x0;
        d = y1 - y0 + g * y1;
        e = y3 - y0 + h * y3;
        f = y0;
        return std::isfinite(g) && std::isfinite(h);
    }

    Point2 project(double u, double v) const noexcept {
        const double w = g * u + h * v + 1.0;
        return {(d * u + e * v + f) / w, (a * u + b * v + c) / w};
    }
};

bool sample_marker_grid(
    const std::vector<double>& img, std::size_t h, std::size_t w,
    const std::array<Point2, 4>& quad, int grid_n,
    std::vector<std::uint8_t>& bits_out) {

    UnitSquareHomography H;
    if (!H.init(quad)) return false;

    std::vector<double> cells(static_cast<std::size_t>(grid_n * grid_n), 0.0);
    std::vector<double> border_vals;
    std::vector<double> inner_vals;

    for (int r = 0; r < grid_n; ++r) {
        for (int c = 0; c < grid_n; ++c) {
            double sum = 0.0;
            for (double dv : {-0.2, 0.0, 0.2}) {
                for (double du : {-0.2, 0.0, 0.2}) {
                    const double u = (static_cast<double>(c) + 0.5 + du) / static_cast<double>(grid_n);
                    const double v = (static_cast<double>(r) + 0.5 + dv) / static_cast<double>(grid_n);
                    const Point2 pt = H.project(u, v);
                    if (pt.y < -0.5 || pt.y > static_cast<double>(h) - 0.5 ||
                        pt.x < -0.5 || pt.x > static_cast<double>(w) - 0.5) {
                        return false;
                    }
                    sum += sample_bilinear_clamped(img.data(), h, w, pt.y, pt.x);
                }
            }
            const double val = sum / 9.0;
            cells[static_cast<std::size_t>(r * grid_n + c)] = val;
            if (r == 0 || r == grid_n - 1 || c == 0 || c == grid_n - 1) {
                border_vals.push_back(val);
            } else {
                inner_vals.push_back(val);
            }
        }
    }

    // Fit 2D linear threshold across the marker using dark border & light inner samples
    std::sort(border_vals.begin(), border_vals.end());
    std::sort(inner_vals.begin(), inner_vals.end());
    const double black_med = border_vals[border_vals.size() / 2];
    const double white_hi = inner_vals[(inner_vals.size() * 3) / 4];
    if (white_hi - black_med < 1e-6) return false;

    // Also compute Otsu threshold on inner cells, anchored by border black level
    const double thresh = 0.5 * (black_med + white_hi);
    int dark_borders = 0;
    for (double bv : border_vals) {
        if (bv < thresh) ++dark_borders;
    }
    if (dark_borders * 10 < static_cast<int>(border_vals.size()) * 8) {
        return false; // border must be overwhelmingly black
    }

    // Refine threshold with Otsu on inner + border median
    double sum_b = 0.0, sum_w = 0.0;
    int cnt_b = 0, cnt_w = 0;
    for (double iv : inner_vals) {
        if (iv < thresh) {
            sum_b += iv;
            ++cnt_b;
        } else {
            sum_w += iv;
            ++cnt_w;
        }
    }
    const double mean_b = (cnt_b > 0) ? (0.5 * black_med + 0.5 * (sum_b / static_cast<double>(cnt_b))) : black_med;
    const double mean_w = (cnt_w > 0) ? (sum_w / static_cast<double>(cnt_w)) : white_hi;
    const double final_th = 0.5 * (mean_b + mean_w);

    const int inner_n = grid_n - 2;
    bits_out.resize(static_cast<std::size_t>(inner_n * inner_n));
    for (int r = 0; r < inner_n; ++r) {
        for (int c = 0; c < inner_n; ++c) {
            const double val = cells[static_cast<std::size_t>((r + 1) * grid_n + (c + 1))];
            bits_out[static_cast<std::size_t>(r * inner_n + c)] = (val >= final_th) ? 1 : 0;
        }
    }
    return true;
}

std::uint64_t rotate90_apriltag(std::uint64_t w, int num_bits) noexcept {
    int p = num_bits;
    int l = 0;
    if ((num_bits % 4) == 1) {
        p = num_bits - 1;
        l = 1;
    }
    const std::uint64_t mask = (num_bits == 64) ? ~0ULL : ((1ULL << num_bits) - 1ULL);
    const std::uint64_t low = l ? (w & 1ULL) : 0ULL;
    w = ((w >> l) << (p / 4 + l)) | ((w >> (3 * p / 4 + l)) << l) | low;
    return w & mask;
}

std::uint64_t rotate_ccw_square(std::uint64_t code, int n) noexcept {
    const int nbits = n * n;
    std::uint64_t out = 0;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const int src_bit = nbits - 1 - (c * n + (n - 1 - r));
            const std::uint64_t b = (code >> src_bit) & 1ULL;
            out = (out << 1) | b;
        }
    }
    return out;
}

void deduplicate_fiducials(std::vector<FiducialDetection>& dets) {
    if (dets.size() <= 1) return;
    std::vector<FiducialDetection> kept;
    for (const auto& d : dets) {
        const double cy = 0.25 * (d.corners[0][0] + d.corners[1][0] + d.corners[2][0] + d.corners[3][0]);
        const double cx = 0.25 * (d.corners[0][1] + d.corners[1][1] + d.corners[2][1] + d.corners[3][1]);
        bool dup = false;
        for (const auto& k : kept) {
            if (k.id != d.id) continue;
            const double ky = 0.25 * (k.corners[0][0] + k.corners[1][0] + k.corners[2][0] + k.corners[3][0]);
            const double kx = 0.25 * (k.corners[0][1] + k.corners[1][1] + k.corners[2][1] + k.corners[3][1]);
            if (std::hypot(cy - ky, cx - kx) < 10.0) {
                dup = true;
                break;
            }
        }
        if (!dup) kept.push_back(d);
    }
    dets.swap(kept);
}

} // namespace

std::vector<FiducialDetection> detect_apriltag(
    const double* image, std::size_t height, std::size_t width,
    std::string_view family) {

    if (!image) {
        throw std::invalid_argument("detect_apriltag: null image pointer");
    }

    const std::string fam = to_lower_ascii(family);
    const std::uint64_t* codes = nullptr;
    std::size_t ncodes = 0;
    const std::uint8_t (*bit_xy)[2] = nullptr;
    int nbits = 0;
    int grid_n = 0;
    int max_hamming = 1;

    if (fam == "tag36h11") {
        codes = k_tag36h11_codes;
        ncodes = std::size(k_tag36h11_codes);
        bit_xy = k_tag36h11_xy;
        nbits = 36;
        grid_n = 8;
        max_hamming = 2;
    } else if (fam == "tag25h9") {
        codes = k_tag25h9_codes;
        ncodes = std::size(k_tag25h9_codes);
        bit_xy = k_tag25h9_xy;
        nbits = 25;
        grid_n = 7;
        max_hamming = 2;
    } else if (fam == "tag16h5") {
        codes = k_tag16h5_codes;
        ncodes = std::size(k_tag16h5_codes);
        bit_xy = k_tag16h5_xy;
        nbits = 16;
        grid_n = 6;
        max_hamming = 1;
    } else {
        throw std::invalid_argument("detect_apriltag: unsupported family '" + std::string(family) + "'");
    }

    if (height < 12 || width < 12) return {};
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::invalid_argument("detect_apriltag: image contains non-finite values");
        }
    }

    const std::vector<double> img(image, image + n);
    const std::vector<std::array<Point2, 4>> quads = extract_quads(img, height, width);

    const int inner_n = grid_n - 2;
    std::vector<FiducialDetection> detections;
    std::vector<std::uint8_t> bits;

    for (const auto& q : quads) {
        if (!sample_marker_grid(img, height, width, q, grid_n, bits)) continue;

        std::uint64_t rcode = 0;
        for (int i = 0; i < nbits; ++i) {
            const int bx = static_cast<int>(bit_xy[i][0]) - 1;
            const int by = static_cast<int>(bit_xy[i][1]) - 1;
            rcode = (rcode << 1) | static_cast<std::uint64_t>(bits[static_cast<std::size_t>(by * inner_n + bx)]);
        }

        int best_id = -1;
        int best_rot = 0;
        int best_h = max_hamming + 1;
        bool tie = false;

        std::uint64_t rot_code = rcode;
        for (int rot = 0; rot < 4; ++rot) {
            for (std::size_t id = 0; id < ncodes; ++id) {
                const int h = std::popcount(rot_code ^ codes[id]);
                if (h < best_h) {
                    best_h = h;
                    best_id = static_cast<int>(id);
                    best_rot = rot;
                    tie = false;
                } else if (h == best_h && static_cast<int>(id) != best_id) {
                    tie = true;
                }
            }
            rot_code = rotate90_apriltag(rot_code, nbits);
        }

        if (best_id >= 0 && best_h <= max_hamming && !tie) {
            FiducialDetection det;
            det.id = best_id;
            for (int i = 0; i < 4; ++i) {
                const auto& p = q[static_cast<std::size_t>((i + best_rot) & 3)];
                det.corners[static_cast<std::size_t>(i)] = {p.y, p.x};
            }
            detections.push_back(det);
        }
    }

    deduplicate_fiducials(detections);
    std::sort(detections.begin(), detections.end(), [](const FiducialDetection& a, const FiducialDetection& b) {
        return a.id < b.id;
    });
    return detections;
}

std::vector<FiducialDetection> detect_aruco(
    const double* image, std::size_t height, std::size_t width,
    std::string_view dictionary) {

    if (!image) {
        throw std::invalid_argument("detect_aruco: null image pointer");
    }

    const std::string dict = to_lower_ascii(dictionary);
    const std::uint64_t* codes = nullptr;
    std::size_t ncodes = 50;
    int inner_n = 0;
    int max_hamming = 1;

    if (dict == "dict_4x4_50") {
        codes = k_aruco_4x4_50;
        inner_n = 4;
        max_hamming = 1;
    } else if (dict == "dict_5x5_50") {
        codes = k_aruco_5x5_50;
        inner_n = 5;
        max_hamming = 2;
    } else if (dict == "dict_6x6_50") {
        codes = k_aruco_6x6_50;
        inner_n = 6;
        max_hamming = 3;
    } else {
        throw std::invalid_argument("detect_aruco: unsupported dictionary '" + std::string(dictionary) + "'");
    }

    if (height < 12 || width < 12) return {};
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::invalid_argument("detect_aruco: image contains non-finite values");
        }
    }

    const std::vector<double> img(image, image + n);
    const std::vector<std::array<Point2, 4>> quads = extract_quads(img, height, width);

    const int grid_n = inner_n + 2;
    std::vector<FiducialDetection> detections;
    std::vector<std::uint8_t> bits;

    for (const auto& q : quads) {
        if (!sample_marker_grid(img, height, width, q, grid_n, bits)) continue;

        std::uint64_t rcode = 0;
        for (int i = 0; i < inner_n * inner_n; ++i) {
            rcode = (rcode << 1) | static_cast<std::uint64_t>(bits[static_cast<std::size_t>(i)]);
        }

        int best_id = -1;
        int best_rot = 0;
        int best_h = max_hamming + 1;
        bool tie = false;

        std::uint64_t rot_code = rcode;
        for (int rot = 0; rot < 4; ++rot) {
            for (std::size_t id = 0; id < ncodes; ++id) {
                const int h = std::popcount(rot_code ^ codes[id]);
                if (h < best_h) {
                    best_h = h;
                    best_id = static_cast<int>(id);
                    best_rot = rot;
                    tie = false;
                } else if (h == best_h && static_cast<int>(id) != best_id) {
                    tie = true;
                }
            }
            rot_code = rotate_ccw_square(rot_code, inner_n);
        }

        if (best_id >= 0 && best_h <= max_hamming && !tie) {
            FiducialDetection det;
            det.id = best_id;
            for (int i = 0; i < 4; ++i) {
                const auto& p = q[static_cast<std::size_t>((i + best_rot) & 3)];
                det.corners[static_cast<std::size_t>(i)] = {p.y, p.x};
            }
            detections.push_back(det);
        }
    }

    deduplicate_fiducials(detections);
    std::sort(detections.begin(), detections.end(), [](const FiducialDetection& a, const FiducialDetection& b) {
        return a.id < b.id;
    });
    return detections;
}

} // namespace slimcv
