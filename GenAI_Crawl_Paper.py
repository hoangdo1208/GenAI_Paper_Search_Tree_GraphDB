# ==============================================================================
# Học Viên: Đỗ Mạnh Hoàng
# MSHV: 25c02032
# Lớp: K35 - Ngành Khoa Học Tích Hợp
# Đại học: Đại học Khoa Học Tự Nhiên - Đại học Quốc Gia thành phố Hồ Chí Minh
# ==============================================================================

import os
import random
import re
import time
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Dict, List, Set, Tuple

import pandas as pd
import requests


@dataclass
class Paper:
    """Lớp dữ liệu (Data Model) đại diện cho một bài báo khoa học."""

    conference: str
    year: int
    title: str
    authors: str
    url: str
    pdf_url: str
    download_status: str = "pending"
    file_size_kb: float = 0.0
    local_pdf_path: str = ""

    def to_dict(self) -> Dict:
        """Chuyển đổi đối tượng Paper sang dictionary để dễ xuất ra CSV/DataFrame."""
        return asdict(self)


class PDFManager:
    """Lớp quản lý việc đặt tên tệp, tải về và xác minh tệp PDF vật lý trên ổ cứng."""

    def __init__(
        self,
        download_dir: str = "Papers",
        headers: Dict[str, str] = None,
        min_size_kb: int = 10,
        timeout: int = 30,
    ):
        """
        Khởi tạo PDFManager.

        Args:
            download_dir: Thư mục lưu trữ các tệp PDF đã tải.
            headers: HTTP Headers dùng khi gửi yêu cầu tải.
            min_size_kb: Dung lượng tối thiểu (KB) để coi một tệp PDF là hợp lệ.
            timeout: Thời gian chờ tối đa (giây) cho mỗi request tải PDF.
        """
        self.download_dir = download_dir
        self.headers = headers or {
            "User-Agent": "Mozilla/5.0 (compatible; ResearchPaperCollector/1.0)"
        }
        self.min_size_kb = min_size_kb
        self.timeout = timeout

        # Tự động tạo thư mục đích nếu chưa tồn tại
        os.makedirs(self.download_dir, exist_ok=True)

    @staticmethod
    def sanitize_filename(name: str, max_length: int = 80) -> str:
        """Làm sạch tiêu đề bài báo để tạo tên tệp hợp lệ trên mọi hệ điều hành."""
        name = re.sub(r'[\\/*?:"<>|]', "", name)
        name = re.sub(r"\s+", "_", name).strip("_.")
        return name[:max_length]

    def build_save_path(self, index: int, paper: Paper) -> str:
        """Tạo đường dẫn lưu tệp PDF đầy đủ dựa trên số thứ tự và thông tin bài báo."""
        safe_title = self.sanitize_filename(paper.title)
        filename = f"{index:03d}_{paper.conference}_{paper.year}_{safe_title}.pdf"
        return os.path.join(self.download_dir, filename)

    def is_valid_pdf_file(self, file_path: str) -> bool:
        """
        Kiểm tra tính hợp lệ vật lý của tệp PDF trên ổ cứng:
        1. Tệp có tồn tại hay không.
        2. Dung lượng có đạt ngưỡng tối thiểu (tránh tệp rỗng hoặc trang HTML báo lỗi nhỏ).
        3. 4 byte đầu tiên (magic bytes) có đúng chữ ký chuẩn b'%PDF' hay không.
        """
        if not file_path or not os.path.isfile(file_path):
            return False

        if os.path.getsize(file_path) < self.min_size_kb * 1024:
            return False

        try:
            with open(file_path, "rb") as f:
                return f.read(4) == b"%PDF"
        except OSError:
            return False

    def _remove_file_if_exists(self, file_path: str) -> None:
        """Hàm nội bộ hỗ trợ xóa an toàn tệp lỗi/tệp tạm."""
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

    def download_and_verify(self, paper: Paper, save_path: str) -> str:
        """
        Tải tệp PDF cho một đối tượng Paper và xác minh vật lý sau khi lưu.

        Returns:
            Chuỗi mô tả trạng thái ('downloaded', 'already_exists', hoặc lý do lỗi).
        """
        # Bỏ qua tải lại nếu tệp đã tồn tại và hợp lệ
        if self.is_valid_pdf_file(save_path):
            return "already_exists"

        # Dọn dẹp tệp hỏng cũ (nếu có) trước khi tải mới
        self._remove_file_if_exists(save_path)

        try:
            with requests.get(
                paper.pdf_url,
                headers=self.headers,
                stream=True,
                timeout=self.timeout,
            ) as response:
                if response.status_code != 200:
                    return f"failed_http_{response.status_code}"

                # Kiểm tra HTTP Content-Type để tránh tải nhầm trang HTML lỗi
                content_type = response.headers.get("Content-Type", "").lower()
                if "pdf" not in content_type and "octet-stream" not in content_type:
                    return "failed_not_pdf_header"

                # Ghi tệp theo từng chunk để tiết kiệm bộ nhớ RAM
                with open(save_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)

            # Kiểm tra lại tệp vật lý sau khi ghi xong xuống đĩa
            if self.is_valid_pdf_file(save_path):
                return "downloaded"

            # Xóa ngay nếu tệp ghi ra bị lỗi định dạng
            self._remove_file_if_exists(save_path)
            return "failed_invalid_pdf_file"

        except Exception as e:
            self._remove_file_if_exists(save_path)
            return f"error: {str(e)}"


class BasePaperFetcher(ABC):
    """Lớp trừu tượng (Abstract Base Class) định nghĩa giao diện chung cho các nguồn thu thập bài báo."""

    def __init__(
        self,
        years: Tuple[int, ...],
        limit_per_year: int = 400,
        headers: Dict[str, str] = None,
        request_delay: float = 1.0,
    ):
        self.years = years
        self.limit_per_year = limit_per_year
        self.headers = headers or {
            "User-Agent": "Mozilla/5.0 (compatible; ResearchPaperCollector/1.0)"
        }
        self.request_delay = request_delay

    @property
    @abstractmethod
    def conference_name(self) -> str:
        """Tên hội nghị (ví dụ: 'NeurIPS', 'ACL')."""
        pass

    @abstractmethod
    def fetch(self) -> List[Paper]:
        """Thu thập danh sách các đối tượng Paper từ nguồn dữ liệu."""
        pass


class NeurIPSFetcher(BasePaperFetcher):
    """Lớp thu thập bài báo hội nghị NeurIPS thông qua OpenReview API v2."""

    BASE_URL = "https://api2.openreview.net/notes"

    @property
    def conference_name(self) -> str:
        return "NeurIPS"

    def fetch(self) -> List[Paper]:
        """Gọi API OpenReview v2 để lấy metadata và link PDF của các bài báo NeurIPS."""
        papers: List[Paper] = []

        for year in self.years:
            print(f"Đang lấy dữ liệu {self.conference_name} {year} từ OpenReview...")
            params = {
                "invitation": f"NeurIPS.cc/{year}/Conference/-/Submission",
                "limit": self.limit_per_year,
                "offset": 0,
            }
            try:
                resp = requests.get(
                    self.BASE_URL, params=params, headers=self.headers, timeout=20
                )
                if resp.status_code != 200:
                    print(
                        f"  [Cảnh báo] {self.conference_name} {year} trả về HTTP {resp.status_code}"
                    )
                    continue

                notes = resp.json().get("notes", [])
                for note in notes:
                    content = note.get("content", {})
                    title = content.get("title", {}).get("value", "").strip()
                    authors_list = content.get("authors", {}).get("value", [])
                    authors = (
                        ", ".join(authors_list)
                        if isinstance(authors_list, list)
                        else str(authors_list)
                    )
                    note_id = note.get("id", "")
                    url = f"https://openreview.net/forum?id={note_id}" if note_id else ""
                    pdf_url = (
                        f"https://openreview.net/pdf?id={note_id}" if note_id else ""
                    )

                    if title and url and pdf_url:
                        papers.append(
                            Paper(
                                conference=self.conference_name,
                                year=year,
                                title=title,
                                authors=authors,
                                url=url,
                                pdf_url=pdf_url,
                            )
                        )
                print(
                    f"  -> Thu thập được {len(notes)} bài từ {self.conference_name} {year}."
                )
            except Exception as e:
                print(
                    f"  [Lỗi] Không thể lấy dữ liệu {self.conference_name} {year}: {e}"
                )

            time.sleep(self.request_delay)

        return papers


class ACLFetcher(BasePaperFetcher):
    """Lớp thu thập bài báo hội nghị ACL từ kho dữ liệu XML công khai của ACL Anthology."""

    XML_URL_TEMPLATE = (
        "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/{year}.acl.xml"
    )

    @property
    def conference_name(self) -> str:
        return "ACL"

    def fetch(self) -> List[Paper]:
        """Phân tích tệp XML của ACL Anthology để lấy metadata và đường dẫn PDF."""
        papers: List[Paper] = []

        for year in self.years:
            print(f"Đang lấy dữ liệu {self.conference_name} {year} từ ACL Anthology...")
            xml_url = self.XML_URL_TEMPLATE.format(year=year)
            try:
                resp = requests.get(xml_url, headers=self.headers, timeout=20)
                if resp.status_code != 200:
                    print(
                        f"  [Cảnh báo] {self.conference_name} {year} trả về HTTP {resp.status_code}"
                    )
                    continue

                root = ET.fromstring(resp.content)
                count = 0

                # Duyệt qua các volume chính (long và short papers)
                for volume in root.findall("volume"):
                    vol_id = volume.attrib.get("id", "")
                    if vol_id not in ("long", "short"):
                        continue

                    for paper_el in volume.findall("paper"):
                        paper_id = paper_el.attrib.get("id", "")
                        title_el = paper_el.find("title")
                        if title_el is None:
                            continue

                        title = "".join(title_el.itertext()).strip()

                        # Ghép tên đầy đủ của từng tác giả
                        author_names = []
                        for author in paper_el.findall("author"):
                            first = (author.findtext("first") or "").strip()
                            last = (author.findtext("last") or "").strip()
                            full_name = f"{first} {last}".strip()
                            if full_name:
                                author_names.append(full_name)

                        authors = ", ".join(author_names)
                        url = f"https://aclanthology.org/{year}.acl-{vol_id}.{paper_id}/"
                        pdf_url = (
                            f"https://aclanthology.org/{year}.acl-{vol_id}.{paper_id}.pdf"
                        )

                        if title and url:
                            papers.append(
                                Paper(
                                    conference=self.conference_name,
                                    year=year,
                                    title=title,
                                    authors=authors,
                                    url=url,
                                    pdf_url=pdf_url,
                                )
                            )
                            count += 1
                            if count >= self.limit_per_year:
                                break
                    if count >= self.limit_per_year:
                        break

                print(
                    f"  -> Thu thập được {count} bài từ {self.conference_name} {year}."
                )
            except Exception as e:
                print(
                    f"  [Lỗi] Không thể lấy dữ liệu {self.conference_name} {year}: {e}"
                )

            time.sleep(self.request_delay)

        return papers


class PaperCollectorApp:
    """
    Lớp điều phối chính của ứng dụng:
    - Gọi các Fetcher để gom nguồn ứng viên.
    - Tải và xác minh vật lý tệp PDF thông qua PDFManager.
    - Tự động lấy bài thay thế nếu có tệp lỗi cho đến khi đủ chỉ tiêu.
    - Xuất kết quả cuối cùng ra tệp CSV.
    """

    CSV_COLUMNS = [
        "conference",
        "year",
        "title",
        "authors",
        "url",
        "pdf_url",
        "download_status",
        "file_size_kb",
        "local_pdf_path",
    ]

    def __init__(
        self,
        fetchers: List[BasePaperFetcher],
        pdf_manager: PDFManager,
        total_target: int = 100,
        output_csv: str = "verified_100_neurips_acl_2023_2025.csv",
        download_delay: float = 1.5,
    ):
        self.fetchers = fetchers
        self.pdf_manager = pdf_manager
        self.total_target = total_target
        self.output_csv = output_csv
        self.download_delay = download_delay

    def _collect_from_pool(
        self,
        pool: List[Paper],
        target_count: int,
        start_index: int,
        tried_urls: Set[str],
    ) -> List[Paper]:
        """
        Chọn ngẫu nhiên bài từ danh sách ứng viên, tải về và xác minh tệp PDF vật lý.
        Bỏ qua và tự động thử bài khác nếu tải thất bại hoặc tệp bị hỏng.
        """
        random.shuffle(pool)
        valid_papers: List[Paper] = []

        for paper in pool:
            if len(valid_papers) >= target_count:
                break
            if paper.url in tried_urls:
                continue

            tried_urls.add(paper.url)
            idx = start_index + len(valid_papers)
            save_path = self.pdf_manager.build_save_path(idx, paper)

            print(
                f"[{idx}] Thử tải ({len(valid_papers) + 1}/{target_count} trong nhóm): "
                f"{paper.conference} {paper.year} - {paper.title[:55]}..."
            )
            status = self.pdf_manager.download_and_verify(paper, save_path)

            if status in (
                "downloaded",
                "already_exists",
            ) and self.pdf_manager.is_valid_pdf_file(save_path):
                paper.download_status = status
                paper.file_size_kb = round(os.path.getsize(save_path) / 1024, 1)
                paper.local_pdf_path = save_path
                valid_papers.append(paper)
                print(f"    -> THÀNH CÔNG ({status}, {paper.file_size_kb} KB)")

                if status == "downloaded":
                    time.sleep(self.download_delay)
            else:
                print(
                    f"    -> THẤT BẠI ({status}) - Tự động bỏ qua và tìm bài thay thế..."
                )
                time.sleep(0.5)

        return valid_papers

    def save_to_csv(self, papers: List[Paper]) -> None:
        """Xuất danh sách các đối tượng Paper hợp lệ ra tệp CSV chuẩn UTF-8 BOM."""
        rows = [p.to_dict() for p in papers]
        df = pd.DataFrame(rows, columns=self.CSV_COLUMNS)
        df.to_csv(self.output_csv, index=False, encoding="utf-8-sig")

    def run(self) -> None:
        """Thực thi toàn bộ quy trình thu thập, xác minh PDF và xuất CSV."""
        pools_by_conf: Dict[str, List[Paper]] = {}
        all_candidates: List[Paper] = []

        # Bước 1: Thu thập nguồn ứng viên từ tất cả Fetcher đã đăng ký
        for fetcher in self.fetchers:
            pool = fetcher.fetch()
            pools_by_conf[fetcher.conference_name] = pool
            all_candidates.extend(pool)

        print(
            "\nTổng nguồn ứng viên: "
            + ", ".join(f"{name}={len(pool)}" for name, pool in pools_by_conf.items())
        )

        # Bước 2: Chia chỉ tiêu đều cho từng hội nghị và tải/xác minh PDF
        target_per_conf = self.total_target // max(len(self.fetchers), 1)
        collected: List[Paper] = []
        tried_urls: Set[str] = set()

        for conf_name, pool in pools_by_conf.items():
            print(
                f"\n--- Thu thập {target_per_conf} PDF hợp lệ từ {conf_name} ---"
            )
            valid = self._collect_from_pool(
                pool=pool,
                target_count=target_per_conf,
                start_index=len(collected) + 1,
                tried_urls=tried_urls,
            )
            collected.extend(valid)

        # Bước 3: Bù thêm bài nếu tổng số PDF hợp lệ chưa đạt total_target
        remaining_needed = self.total_target - len(collected)
        if remaining_needed > 0:
            print(
                f"\n--- Bù thêm {remaining_needed} bài để đủ {self.total_target} PDF hợp lệ ---"
            )
            leftover = [p for p in all_candidates if p.url not in tried_urls]
            extra = self._collect_from_pool(
                pool=leftover,
                target_count=remaining_needed,
                start_index=len(collected) + 1,
                tried_urls=tried_urls,
            )
            collected.extend(extra)

        # Bước 4: Xuất kết quả metadata ra CSV và in báo cáo tổng kết
        self.save_to_csv(collected)

        print("\n" + "=" * 60)
        print(
            f"HOÀN TẤT! Đã xác minh vật lý thành công: {len(collected)}/{self.total_target} file PDF hợp lệ."
        )
        print(f"Metadata chi tiết đã lưu tại: {self.output_csv}")
        print(f"Thư mục chứa PDF: {os.path.abspath(self.pdf_manager.download_dir)}")
        print("=" * 60)


if __name__ == "__main__":
    years = (2023, 2024, 2025)

    # Khởi tạo các thành phần theo kiến trúc OOP (Dependency Injection)
    pdf_manager = PDFManager(download_dir="Papers", min_size_kb=10)
    fetchers = [
        NeurIPSFetcher(years=years, limit_per_year=400),
        ACLFetcher(years=years, limit_per_year=400),
    ]

    app = PaperCollectorApp(
        fetchers=fetchers,
        pdf_manager=pdf_manager,
        total_target=100,
        output_csv="verified_100_neurips_acl_2023_2025.csv",
        download_delay=1.5,
    )
    app.run()