"""Bundle the same-input head diagnostic from stage.py."""
from pathlib import Path
import stage_report

source = stage_report.bundle()
source = source.replace('"--filter=blob:none", ', '')
source = source.replace('for mode in ("native", "unmasked", "projection", "both"):', 'for mode in ("unmasked",):')
source = source.replace('    Path("probe.cpp").write_text(src)', '''
    marker = "            if (j < 2) {"
    pos = src.index(marker, src.index("// Update reference points via bbox head"))
    src = src[:pos] + """
            {
                auto stem = std::to_string(li) + "_" + std::to_string(j);
                FILE *fp = fopen(("delta_" + stem).c_str(),"wb");
                fwrite(out.data(),4,out.size(),fp);
                fclose(fp);
                auto w = tensor_to_f32(ctx->decoder.dec_bbox_w[li][j]);
                auto b = tensor_to_f32(ctx->decoder.dec_bbox_b[li][j]);
                fp = fopen(("params_" + stem).c_str(),"wb");
                fwrite(w.data(),4,w.size(),fp);
                fwrite(b.data(),4,b.size(),fp);
                fclose(fp);
            }
    """ + src[pos:]
    Path("probe.cpp").write_text(src)''')
source = source.replace('        emit(dict(name=name, mode=mode, shared=len(common), metrics=metrics))', '''
        def read(k):
            return torch.from_numpy(np.fromfile(k, "<f4")).cuda()

        def diff(a, b):
            return round(float((a-b).abs().max()), 8)

        with torch.inference_mode():
            points = read("/tmp/cpp_ref_points.bin").reshape(300,4)
            for i, head in enumerate(inner.decoder.bbox_embed):
                hidden = read(f"/tmp/cpp_dec_{i}.bin").reshape(300,256)
                previous = points
                points = read(f"ref_{i}.bin").reshape(300,4)
                from transformers.models.rt_detr_v2.modeling_rt_detr_v2 import inverse_sigmoid
                hf = (head(hidden) + inverse_sigmoid(previous)).sigmoid()
                rows = []
                for j, layer in enumerate(head.layers):
                    key = f"{i}_{j}"
                    params = read("params_" + key)
                    value = read("delta_" + key).reshape(-1,300).T
                    w, b = layer.weight, layer.bias
                    rows.append([diff(params[:w.numel()],w.T.flatten()), diff(params[w.numel():],b),
                                 diff(layer(hidden),value), round(float(value.abs().max()),6)])
                    hidden = value.relu()
                gold = torch.from_numpy(ref[f"ref_{i}"][left]).cuda()
                print("BOX",name,i,rows,"replay",diff(points,hf),"gold",diff(points[right],gold),
                      "direct",diff((inverse_sigmoid(previous)+value).sigmoid(),points),flush=True)
''')
Path("head.py").write_text(source, encoding="utf-8")
