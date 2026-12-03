"""FP32 inference-only deformable attention on Jittor CUDA.

Coordinates follow MMCV's zero-padded bilinear sampling with
align_corners=False: x = normalized_x * width - 0.5.
No native PyTorch extension or CPU fallback is used.
"""
import jittor as jt


def deformable_attention(value, spatial_shapes, level_start_index,
                         sampling_locations, attention_weights):
    if not jt.flags.use_cuda:
        raise RuntimeError('This inference operator requires Jittor CUDA')
    if any(str(x.dtype) != 'float32' for x in
           (value, sampling_locations, attention_weights)):
        raise TypeError('Deformable attention currently supports FP32 only')
    batch, _, heads, channels = value.shape
    b, queries, h, levels, points, coordinates = sampling_locations.shape
    if (b, h, coordinates) != (batch, heads, 2):
        raise ValueError('Incompatible value and sampling location shapes')
    if list(attention_weights.shape) != [batch, queries, heads, levels, points]:
        raise ValueError('Incompatible attention weight shape')
    if list(spatial_shapes.shape) != [levels, 2] or list(level_start_index.shape) != [levels]:
        raise ValueError('Incompatible level metadata shape')
    return jt.code(
        [batch, queries, heads * channels], 'float32',
        [value, spatial_shapes, level_start_index, sampling_locations, attention_weights],
        cuda_src=r'''
        __global__ static void sample_attention(@ARGS_DEF) {
            @PRECALC
            const int channels = in0_shape3;
            const int heads = in0_shape2;
            const int queries = in3_shape1;
            const int total = out_shape0 * out_shape1 * out_shape2;
            for (int index=blockIdx.x*blockDim.x+threadIdx.x;
                 index<total; index+=blockDim.x*gridDim.x) {
                int t=index;
                const int channel=t%channels; t/=channels;
                const int head=t%heads; t/=heads;
                const int query=t%queries;
                const int batch=t/queries;
                float result=0.0f;
                for (int level=0; level<in1_shape0; ++level) {
                    const int height=(int)@in1(level,0);
                    const int width=(int)@in1(level,1);
                    const int start=(int)@in2(level);
                    for (int point=0; point<in3_shape4; ++point) {
                        const float x=@in3(batch,query,head,level,point,0)*width-0.5f;
                        const float y=@in3(batch,query,head,level,point,1)*height-0.5f;
                        if (x>-1 && y>-1 && x<width && y<height) {
                            const int x0=(int)floorf(x), y0=(int)floorf(y);
                            const int x1=x0+1, y1=y0+1;
                            const float lx=x-x0, ly=y-y0;
                            const float hx=1-lx, hy=1-ly;
                            float v00=0, v01=0, v10=0, v11=0;
                            if (y0>=0 && x0>=0)
                                v00=@in0(batch,start+y0*width+x0,head,channel);
                            if (y0>=0 && x1<width)
                                v01=@in0(batch,start+y0*width+x1,head,channel);
                            if (y1<height && x0>=0)
                                v10=@in0(batch,start+y1*width+x0,head,channel);
                            if (y1<height && x1<width)
                                v11=@in0(batch,start+y1*width+x1,head,channel);
                            const float sampled=hy*hx*v00+hy*lx*v01+ly*hx*v10+ly*lx*v11;
                            result+=sampled*@in4(batch,query,head,level,point);
                        }
                    }
                }
                @out(batch,query,head*channels+channel)=result;
            }
        }
        sample_attention<<<(out_shape0*out_shape1*out_shape2+255)/256,256>>>(@ARGS);
        ''').stop_grad()
