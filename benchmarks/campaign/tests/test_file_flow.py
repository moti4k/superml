import hashlib
import json
from pathlib import Path
import tempfile
from textwrap import dedent
import unittest

from ml_system.campaign import file_flow, research_index
from ml_system.campaign.code_flow import trace_source


def extract(code):
    trace = file_flow.FileTrace()
    trace_source(Path("source.py"), dedent(code).encode(), trace)
    return {(item.direction, item.artifact, item.encoding) for item in trace.files}, trace.cwd_changed


class FileFlowTests(unittest.TestCase):
    def test_resolved_paths_extensions_and_exact_formats(self):
        rows, _ = extract("""
            import pandas as pd
            from pathlib import Path
            import numpy as np
            folder = Path("data") / "fit"
            x = pd.read_parquet(folder / "raw.parquet")
            suffix = "encoded"
            np.save(folder / f"{suffix}", x)
            x.to_csv(folder / "export.csv")
            x.to_csv(folder / "not_csv.parquet")
        """)
        self.assertEqual(rows, {
            ("read", "data/fit/raw.parquet", "parquet"),
            ("write", "data/fit/encoded.npy", "numpy"),
            ("write", "data/fit/export.csv", "csv"),
        })

    def test_does_not_infer_paths_or_sinks_from_unresolved_values(self):
        rows, cwd = extract("""
            import os
            import pandas as pd
            x = pd.read_csv("data/observed.csv")
            x.to_csv("../outside.csv")
            x.to_csv("data/secret.csv")
            x.to_csv("data/append.csv", mode="a")
            unknown.to_csv("data/unknown.csv")
            pd.read_csv("folder" / "invalid.csv")
            pd.read_csv("/shared/input.csv")
            pd.read_csv("data/" + provided_filename)
            os.chdir("folder")
        """)
        self.assertTrue(cwd)
        self.assertEqual(rows, {("read", "data/observed.csv", "csv")})

    def test_handoff_requires_unique_writer_shared_revision_and_format(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "receipts.json"
            files = [
                ("fit.py", "a", "import numpy as np\nnp.save('data/source', x)"),
                ("infer.py", "a", "import numpy as np\nnp.load('./data/source.npy')"),
                ("another-revision.py", "b", "import numpy as np\nnp.load('data/source.npy')"),
                ("first.py", "a", "import pandas as pd\npd.DataFrame(x).to_csv('ambiguous.csv')"),
                ("second.py", "a", "import pandas as pd\npd.DataFrame(y).to_csv('ambiguous.csv')"),
                ("read-csv.py", "a", "import pandas as pd\npd.read_csv('ambiguous.csv')"),
                ("cwd.py", "a", "import os\nimport numpy as np\nos.chdir('elsewhere')\nnp.load('data/source.npy')"),
            ]
            rows = []
            for name, revision, source in files:
                code = source.encode()
                (root / name).write_bytes(code)
                rows.append(dict(contest="sample", provider="kaggle", repository="org/repo",
                                 commit=revision * 40, path=name, local=name,
                                 sha256=hashlib.sha256(code).hexdigest()))
            manifest.write_text(json.dumps(rows))
            flows = root / "handoff.sqlite3"
            result = file_flow.build(manifest, root, flows)
            self.assertEqual(result["handoffs"], 1)
            index = root / "research.sqlite3"
            research_index.build(index, handoffs=flows)
            with research_index.connect(index) as db:
                graph, = research_index.repository_graphs(db, "sample")
                self.assertEqual({v["id"] for v in graph["nodes"]}, {"fit.py", "infer.py"})
                edge, = graph["edges"]
                self.assertEqual((edge["from"], edge["to"], edge["artifact"]), ("fit.py", "infer.py", "data/source.npy"))
                self.assertEqual(edge["write_site"]["line"], 2)
                self.assertEqual(research_index.coverage(db)["static_file_handoffs"], 1)
